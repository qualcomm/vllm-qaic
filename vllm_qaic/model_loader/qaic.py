# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

"""Utilities for selecting and loading qaic models."""

import json
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from queue import Queue
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftConfig
from transformers import PretrainedConfig

from vllm.config import ModelConfig, VllmConfig
from vllm.entrypoints.openai.models.protocol import LoRAModulePath
from vllm_qaic.logger import init_logger
from vllm_qaic.utils.qaic_utils import KVCacheKind
from vllm.model_executor.layers.pooler.common import ClassifierFn
from vllm.model_executor.layers.pooler.seqwise import (
    SequencePoolingFn,
    SequencePoolingMethod,
    pooler_for_classify,
    pooler_for_embed,
)
from vllm.model_executor.layers.pooler.special import BgeM3Pooler, DispatchPooler
from vllm.model_executor.layers.pooler.tokwise import (
    AllPool,
    pooler_for_token_classify,
    pooler_for_token_embed,
)
from vllm.model_executor.models.interfaces import SupportsLoRA
from vllm.platforms import current_platform
from vllm.transformers_utils.config import _CONFIG_REGISTRY
from vllm.utils.math_utils import cdiv
from vllm.v1.outputs import LogprobsTensors, SamplerOutput
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sampler import Sampler

from vllm_qaic.platform import AIC_HW_VERSION_AI200
from vllm_qaic.utils.qaic_utils import (
    DFLASH_MODEL_TYPES,
    DFLASH_VLM_MODEL_TYPES,
    _clean_config,
    compute_max_decode_tokens,
)

from .m3_kv_layout import attention_cp1_to_cpn, index_cp1_to_cpn

logger = init_logger(__name__)

lock = threading.Lock()

UINT16_MAX = np.iinfo(np.uint16).max  # 65535


class QaicCompilationComplete(Exception):
    def __init__(
        self,
        message=(
            "Compilation is done, exiting from backend via "
            "raising a dummy exception, please ignore this exception"
        ),
    ):
        super().__init__(message)


class QaicCausalLM(nn.Module, SupportsLoRA):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    # LoRA specific attributes
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }
    embedding_padding_modules = ["lm_head"]

    def __init__(
        self,
        vllm_config: VllmConfig,
        pooling: SequencePoolingMethod | SequencePoolingFn | None = None,
        classifier: ClassifierFn | None = None,
    ) -> None:
        super().__init__()
        model_config = vllm_config.model_config
        config = model_config.hf_config
        additional_config = vllm_config.additional_config or {}
        override_qaic_config = additional_config.get("override_qaic_config") or {}

        pooler_config = vllm_config.model_config.pooler_config
        self._pooler = None
        self.is_pooling_model = False
        self.task: str | None = None
        if vllm_config.model_config.runner_type == "pooling":
            self.is_pooling_model = True
            _token_classify_pooler = pooler_for_token_classify(
                pooler_config,
                pooling=AllPool(),
                classifier=classifier,
            )
            _embed_pooler = pooler_for_embed(pooler_config)
            poolers = {
                "token_embed": pooler_for_token_embed(pooler_config),
                "embed": _embed_pooler,
                "token_classify": _token_classify_pooler,
                "classify": pooler_for_classify(
                    pooler_config,
                    pooling=pooling,
                    act_fn=None,  # softmax not applied; raw logits returned
                ),
            }
            # "embed&token_classify" is BGE-M3 specific (upstream vLLM only registers
            # it for BgeM3EmbeddingModel). vLLM's ModelConfig.get_pooling_task() gives
            # it priority over "embed", so advertising it for every model makes the
            # OpenAI server skip the /v1/embeddings endpoint (HTTP 501) unless
            # --pooler-config '{"task": "embed"}' is passed.
            if "BgeM3EmbeddingModel" in (model_config.architectures or []):
                poolers["embed&token_classify"] = BgeM3Pooler(
                    token_classify_pooler=_token_classify_pooler,
                    embed_pooler=_embed_pooler,
                )
            self._pooler = DispatchPooler(poolers)
            self.hidden_dimension = model_config.get_hidden_size()
            self.encode_num_logits_buffer: dict | None = None
            self.is_qaic_pooler = False
            self.normalize = False
            self.softmax = False
            if override_qaic_config.get("pooling_device", None) == "qaic":
                self.is_qaic_pooler = True
                self.normalize = bool(override_qaic_config.get("normalize", False))
                self.softmax = bool(override_qaic_config.get("softmax", False))
            # Upstream vLLM v0.23 removed "score" as a PoolingTask;
            # cross-encoder scoring maps to "classify" instead.
            _raw_task: str | None = override_qaic_config.get("task", None)
            self.task = "classify" if _raw_task == "score" else _raw_task

        # TODO: Add new variables for turbo

        self.config = config
        self.vocab_size = config.get_text_config().vocab_size
        # `override_qaic_config["prefill_seq_len"]` defines the prefill chunk length.
        self.prefill_seq_len: int
        if self.config.model_type == "whisper":
            # Encoder-decoder models have chunked prefill disabled by vllm,
            # but QAIC still requires a prefill sequence length.
            # For whisper, the prefill sequence length is fixed to 1.
            self.prefill_seq_len = 1
        else:
            assert "prefill_seq_len" in override_qaic_config, (
                "Prefill seq_len missing in override_qaic_config"
            )
            prefill_seq_len = override_qaic_config["prefill_seq_len"]
            self.prefill_seq_len = cast(
                int,
                max(prefill_seq_len)
                if isinstance(prefill_seq_len, (list, tuple))
                else int(prefill_seq_len),
            )

        self.ctx_len = model_config.max_model_len
        sparse_attention_config = getattr(
            model_config.hf_text_config, "sparse_attention_config", None
        )
        self.index_block_size = (
            sparse_attention_config.get("sparse_block_size")
            if sparse_attention_config
            else None
        )
        self.native_kv_heads = model_config.get_total_num_kv_heads()
        self.decode_bsz = vllm_config.scheduler_config.max_num_seqs
        self.full_batch_size = vllm_config.scheduler_config.max_num_seqs
        self.prefill_bsz = 1
        self.lora_mode = bool(vllm_config.lora_config)
        self.last_decode = False
        self.num_spec_tokens = 0
        # Keep borrowed [1, vocab] penalty rows alive until decode completes.
        self._ods_handoff_buffers: list[np.ndarray] = []
        self.include_sampler = override_qaic_config.get("aic_include_sampler", False)
        self.return_pdfs = bool(
            self.include_sampler and override_qaic_config.get("aic_return_pdfs", False)
        )
        if self.include_sampler:
            # Clamp QEff sampler top-k capacity to the model vocabulary size.
            self.max_top_k_ids = min(
                int(override_qaic_config.get("max_top_k_ids", 512)),
                self.vocab_size,
            )
        if vllm_config.speculative_config:
            self.num_spec_tokens = vllm_config.speculative_config.num_speculative_tokens
        self.max_decode_tokens = compute_max_decode_tokens(
            vllm_config.speculative_config
        )

        self.num_logits_to_keep: int | None = None
        self.is_spec_decode_target_model = False
        # pending_exec_queue of each in-flight async prefill batch, oldest first
        self.pending_prefill_batch_queues: deque[Queue] = deque()

        # Variable-K decode specializations: compile with [0, K] for ngram/suffix
        # and dispatch to the smallest kernel that covers actual proposals each step.
        _method = (
            vllm_config.speculative_config.method
            if vllm_config.speculative_config
            else None
        )
        self.is_dflash_target = _method == "dflash"
        self.dflash_disagg = _method == "dflash" and bool(
            vllm_config.kv_transfer_config
        )
        self.dflash_context_kv = self.dflash_disagg and bool(
            (override_qaic_config.get("qaic_config") or {}).get("dflash_context_kv")
        )
        if self.dflash_context_kv:
            self._context_target_cache_count = (
                2 * config.get_text_config().num_hidden_layers
            )
            draft_config = vllm_config.speculative_config.draft_model_config.hf_config
            self._context_draft_heads = draft_config.num_key_value_heads
            self._context_draft_cache_count = 2 * draft_config.num_hidden_layers
        self._dflash_pipeline_buffers: list[dict[str, np.ndarray]] = []
        self._dflash_pipeline_pending: dict[int, tuple] = {}
        self._dflash_prefill_hidden: dict[int, np.ndarray] = {}
        self.is_kv_consumer: bool = bool(
            vllm_config.kv_transfer_config
            and vllm_config.kv_transfer_config.kv_role == "kv_consumer"
        )
        _uses_variable_k = _method in ("ngram", "suffix") or (
            _method == "draft_model" and self.is_kv_consumer
        )
        self.decode_ks: list[int] = (
            [0, self.num_spec_tokens]
            if _uses_variable_k and self.num_spec_tokens > 0
            else [self.num_spec_tokens]
        )
        # DFlash public num_speculative_tokens already excludes the slot-0 bonus
        # token, so the TLM decodes exactly that many spec tokens.
        if _method == "dflash" and self.num_spec_tokens > 0:
            self.decode_ks = [self.num_spec_tokens]
        # active_k is updated per step by QaicModelRunner; defaults to max K.
        self.active_k: int = self.decode_ks[-1]

        self.sampler = Sampler(logprobs_mode=model_config.logprobs_mode)
        self.pad = np.full(self.prefill_seq_len, fill_value=-1, dtype=np.int64)

        # Pre-allocate one input dict per K for static dispatch shapes.
        self.decode_batch_inputs_by_k: dict[int, dict] = {}
        self.decode_logits_by_k: dict[int, dict] = {}
        self.decode_num_logits_buffer_by_k: dict[int, dict] = {}
        for _k in self.decode_ks:
            self.decode_batch_inputs_by_k[_k] = self._make_decode_batch_input_for_k(_k)
            _mdt = _k + 1
            self.decode_logits_by_k[_k] = dict(
                logits=np.empty(
                    (self.decode_bsz, _mdt, self.vocab_size), dtype=np.float32
                )
            )
            self.decode_num_logits_buffer_by_k[_k] = dict(
                num_logits_to_keep=np.empty((_mdt, 1), dtype=np.int64)
            )

        # Backward-compat alias pointing at the max-K input dict.
        self.decode_batch_inputs = self.decode_batch_inputs_by_k[self.decode_ks[-1]]
        self.decode_logits = self.decode_logits_by_k[self.decode_ks[-1]]
        self.decode_num_logits_buffer = self.decode_num_logits_buffer_by_k[
            self.decode_ks[-1]
        ]
        self.list_of_comp_ctx_lengths: dict[int, np.ndarray] | None = None
        # Async scheduling
        self.use_async_scheduling = vllm_config.scheduler_config.async_scheduling
        # Pooling
        self.is_pooling_model = vllm_config.model_config.runner_type == "pooling"
        # Multimodal
        self.uses_mrope = model_config.uses_mrope
        self.is_vision_encoder = False
        self.is_multimodal_model = vllm_config.model_config.is_multimodal_model

    def forward(
        self,
        input_ids: np.ndarray,
        positions: np.ndarray,
        batch_indices: np.ndarray,
        is_prompt: bool,
        lora_ids: np.ndarray | None = None,
        sampling_params: dict[str, np.ndarray] | None = None,
        kv_caches: list[list[np.ndarray]] | None = None,
        callback: Callable | None = None,
        mm_kwargs_list: list[dict] | None = None,
        prefill_is_partial: list[bool] | None = None,
        prefill_cum_sum: np.ndarray | None = None,
        logits: np.ndarray | None = None,
        block_table: np.ndarray | None = None,
        slot_id: np.ndarray | None = None,
        num_prompt_tokens_prefill: np.ndarray | None = None,
        tlm_prefill_hidden_chunks: list[np.ndarray] | None = None,
        dflash_decode_hidden_buf: np.ndarray | None = None,
        prefill_output_offset: int = 0,  # First prefill row after decode rows.
        penalty_token_ids: list[tuple[list[int], list[int]]] | None = None,
    ) -> Queue | None:
        if (
            is_prompt
            and getattr(self, "dflash_hybrid", False)
            and not (
                getattr(self, "dflash_context_kv", False) and self.disagg_producer_en
            )
        ):
            # A new prompt must not inherit a pending prefix from a reused cache slot.
            self._dflash_prefix_positions[:, batch_indices] = -1
            self._dflash_decode_slots = None
        if self.is_pooling_model and not self.is_multimodal_model:
            output = self._run_encode(prefill_cum_sum, input_ids, positions)
            return output
        elif is_prompt and (self.disagg_producer_en or self.disagg_serving_en):
            assert kv_caches is not None
            if self.disagg_producer_en:
                assert prefill_is_partial is not None
                pending_prefill_exec_queue: Queue[Any] = Queue()
                self._run_pipeline_prefill(
                    input_ids,
                    positions,
                    batch_indices,
                    prefill_cum_sum,
                    pending_prefill_exec_queue,
                    kv_caches,
                    prefill_is_partial,
                    lora_ids,
                    callback,
                    mm_kwargs_list,
                    logits,
                    block_table,
                    slot_id,
                    num_prompt_tokens_prefill,
                )
                return pending_prefill_exec_queue
            else:
                self._kv_handoff(batch_indices, kv_caches, penalty_token_ids)
        else:
            with lock:  # TODO: Re-evaluate if needed for MultiProcExecutor
                if is_prompt:
                    pending_prefill_exec_queue = Queue()
                    self._run_prefill(
                        input_ids,
                        positions,
                        batch_indices,
                        prefill_cum_sum,
                        pending_prefill_exec_queue,
                        logits,
                        lora_ids,
                        mm_kwargs_list,
                        tlm_prefill_hidden_chunks,
                        sampling_params=sampling_params,
                        prefill_output_offset=prefill_output_offset,
                        block_table=block_table,
                        slot_id=slot_id,
                    )
                    return pending_prefill_exec_queue
                else:
                    self._run_decode(
                        input_ids,
                        positions,
                        batch_indices,
                        logits,
                        lora_ids,
                        sampling_params=sampling_params,
                        block_table=block_table,
                        slot_id=slot_id,
                        callback=callback,
                        dflash_decode_hidden_buf=dflash_decode_hidden_buf,
                    )
        return None

    @property
    def pooler(self):
        if self._pooler is None:
            raise ValueError("Pooler is not initialized")
        return self._pooler

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        sampling_metadata: SamplingMetadata | None = None,
    ) -> torch.Tensor:
        # QAIC runtime returns logits directly
        return hidden_states

    def sample(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        next_token: dict[str, Any] | None = None,
    ) -> SamplerOutput | None:
        if self.include_sampler:
            # ODS callers always pass the output dict when include_sampler is set.
            ods_outputs = cast(dict[str, Any], next_token)
            tokens = ods_outputs["next_tokens"]
            # Retain ordered chunk buffers; the final chunk wins for each row.
            for row, source in ods_outputs.pop("_prefill_sources", []):
                tokens[row, : source.shape[1], :] = source

            if self.return_pdfs:
                probs = ods_outputs["probs"]
                for row, source in ods_outputs.pop("_prefill_probs_sources", []):
                    probs[row, : source.shape[1], :] = source
            else:
                probs = None
            tokens_tensor = torch.as_tensor(tokens[:, :, 0], dtype=torch.int64)
            logprobs_tensors = None
            if sampling_metadata.max_num_logprobs is not None and probs is not None:
                probs_tensor = torch.as_tensor(
                    probs[: logits.shape[0]], dtype=torch.float32
                ).reshape(-1, probs.shape[-1])
                raw_logprobs = torch.log(probs_tensor)
                if sampling_metadata.max_num_logprobs == -1:
                    logprobs_tensors = LogprobsTensors(
                        torch.empty(0), raw_logprobs, torch.empty(0)
                    )
                else:
                    logprobs_tensors = self.sampler.gather_logprobs(
                        raw_logprobs,
                        sampling_metadata.max_num_logprobs,
                        token_ids=tokens_tensor[: logits.shape[0]].reshape(-1),
                    )
            elif sampling_metadata.max_num_logprobs is not None:
                logger.warning_once(
                    "Logprobs with on-device sampling need aic_return_pdfs=true; "
                    "requests that ask for them get none."
                )
            return SamplerOutput(
                tokens_tensor[: logits.shape[0]],
                logprobs_tensors,
            )

        next_tokens = self.sampler(logits, sampling_metadata)
        return next_tokens

    def get_comp_ctx_lengths(self):
        comp_ctx_lengths_prefill, comp_ctx_lengths_decode = [], []
        if "comp_ctx_lengths" not in self.session.binding_index_map:
            return None, None
        input_idx = self.session.binding_index_map["input_ids"]
        ccl_idx = self.session.binding_index_map["comp_ctx_lengths"]
        for i in range(len(self.session.allowed_shapes)):
            if self.session.allowed_shapes[i][input_idx][1][1] == self.prefill_seq_len:
                comp_ctx_lengths_prefill.append(
                    self.session.allowed_shapes[i][ccl_idx][1][0]
                )
            if (
                self.session.allowed_shapes[i][input_idx][1][1] == 1
                or self.num_logits_to_keep
            ):
                comp_ctx_lengths_decode.append(
                    self.session.allowed_shapes[i][ccl_idx][1][0]
                )

        comp_ctx_lengths_prefill.sort()
        comp_ctx_lengths_decode.sort()
        if comp_ctx_lengths_prefill or comp_ctx_lengths_decode:
            self.list_of_comp_ctx_lengths = {
                comp_ctx_len: np.empty(comp_ctx_len, dtype=np.int64)  # nosemgrep
                for comp_ctx_len in comp_ctx_lengths_prefill + comp_ctx_lengths_decode
            }
        return comp_ctx_lengths_prefill or None, comp_ctx_lengths_decode or None

    def get_num_kv_blocks_per_batch(self):
        block_table_idx = self.session.binding_index_map["block_table"]
        return self.session.allowed_shapes[0][block_table_idx][1][1]

    def _decode_ks_from_session(self) -> list[int]:
        """Derive which K values are compiled in this QPC from session.allowed_shapes.

        Reads the ``input_ids`` binding shapes and collects every distinct
        ``seq_len`` value that does NOT match ``prefill_seq_len``.  Each such
        value ``s`` corresponds to ``K = s - 1``, or ``K = s // 2 - 1``
        for DFlash hybrid QPCs with equal replay and verification blocks.

        Falls back to ``self.decode_ks`` (set at init time from the method name)
        if allowed_shapes is unavailable or empty.  This makes the feature
        transparent: old QPCs compiled without a K=0 spec continue to work
        unchanged because ``decode_ks`` stays at ``[max_k]``.
        """
        try:
            input_idx = self.session.binding_index_map["input_ids"]
            ks: list[int] = []
            for i in range(len(self.session.allowed_shapes)):
                s = self.session.allowed_shapes[i][input_idx][1][1]
                if s != self.prefill_seq_len:
                    k = (s // 2 if getattr(self, "dflash_hybrid", False) else s) - 1
                    if k not in ks:
                        ks.append(k)
            if ks:
                return sorted(ks)
        except Exception:
            pass
        return list(self.decode_ks)

    def to_host_array(self, binding_name: str, buffer: np.ndarray) -> np.ndarray:
        """Expose QPC output conversion without leaking the session to runners."""
        return self.session.to_host_array(binding_name, buffer)

    @staticmethod
    def _warn_on_decode_k_mismatch(
        configured_decode_ks: list[int], session_decode_ks: list[int]
    ) -> None:
        configured = set(configured_decode_ks)
        available = set(session_decode_ks)
        extra_qpc_ks = sorted(available - configured)
        missing_qpc_ks = sorted(configured - available)

        if extra_qpc_ks:
            logger.warning(
                "QPC contains extra decode specializations for K=%s; vLLM "
                "configured K=%s.",
                extra_qpc_ks,
                sorted(configured),
            )
        if missing_qpc_ks:
            logger.warning(
                "QPC is missing decode specializations for configured K=%s; "
                "available QPC K=%s will be used.",
                missing_qpc_ks,
                sorted(available),
            )

    def load_model(
        self,
        qpc_path: str,
        device_id: list,
        num_logits_to_keep: int | None = None,
        stages: int | None = 1,
        kv_transfer_role: str | None = None,
    ) -> None:
        self.qpc_path: str = qpc_path
        self.device_id: list = device_id
        self.num_logits_to_keep = num_logits_to_keep
        self.stages: int = stages if stages is not None else 1
        self.disagg_serving_en = kv_transfer_role is not None
        self.disagg_producer_en = kv_transfer_role == "kv_producer"

        logger.info("Loading QPC...")
        logger.info(
            "This may take some time, please don't press CTRL-C during this phase..."
        )
        s = time.perf_counter()
        cluster_id = None
        if self.disagg_serving_en:
            cluster_id = "prefill" if self.disagg_producer_en else "decode"
        else:
            self.stages = 1
        from .qaic_session_np import QAICInferenceSession

        self.session = QAICInferenceSession(
            qpc_path,
            full_batch_size=self.full_batch_size,
            device_ids=device_id,
            stages=self.stages,
            cluster_id=cluster_id,
            use_async_scheduling=self.use_async_scheduling,
            model_arch_hf=getattr(self.config, "architectures", None),
        )

        # ODS QPCs do not expose logits; use a dummy 3D shape for bookkeeping.
        self.logits_ndim = 3 if self.include_sampler else self.session.get_logits_ndim()
        # Resolve the logits output dtype directly from the QPC binding so the
        # host-side logits buffers match exactly (e.g. float16 for mxfp6/mxint8
        # models, float32 for full-precision ones). Falls back to float32.
        _logits_info = None
        if not self.include_sampler:
            _logits_info = self.get_io_shape_and_dtype("logits", is_input=False)
        self.logits_dtype = (
            np.dtype(_logits_info[1]) if _logits_info is not None else np.float32
        )

        if "block_table" in self.session.input_names:
            self.num_gpu_blocks_per_batch = self.get_num_kv_blocks_per_batch()

        e = time.perf_counter() - s
        logger.info("Successfully loaded QPC in %s secs", e)
        if getattr(self, "dflash_context_kv", False):
            self._validate_context_kv_bindings()

        # Bind exported hidden states even when no caller consumes them,
        # including warm-up runs. The output name depends on the QPC.
        self.tlm_hidden_states_name = (
            "target_hidden_states"
            if self.is_dflash_target
            and "target_hidden_states" in self.session.output_names
            else "hidden_states"
        )
        _hs_info = self.get_io_shape_and_dtype(
            self.tlm_hidden_states_name, is_input=False
        )
        self.tlm_hidden_size = _hs_info[0][-1] if _hs_info is not None else None
        if _hs_info is not None and self.is_dflash_target:
            self.tlm_hidden_size = self._get_tlm_hidden_size()
        self._prefill_hidden_scratch: np.ndarray | None = None
        if _hs_info is not None and not isinstance(self.prefill_seq_len, (list, tuple)):
            _hidden_size = (
                self.tlm_hidden_size
                if self.is_dflash_target
                else self.config.get_text_config().hidden_size
            )
            self._prefill_hidden_scratch = np.zeros(  # nosemgrep
                (1, self.prefill_seq_len, _hidden_size), dtype=_hs_info[1]
            )

        # Resolve CCL lengths before loading multimodal model since
        # multimodal dummy input shapes depend on whether CCL is enabled.
        self.comp_ctx_lengths_prefill, self.comp_ctx_lengths_decode = (
            self.get_comp_ctx_lengths()
        )

        if self.is_multimodal_model:
            self._load_multimodal()
            if self.is_vision_encoder:
                # The vision encoder runs standalone, outside the prefill/decode
                # paradigm, so remaining configs do not apply.
                return
        self.prefill_num_logits_buffer = None
        if self.include_sampler:
            # Shared outputs for decode and completed non-disagg prefill rows.
            self.decode_next_tokens: dict[str, np.ndarray] | None = {
                "next_tokens": np.zeros(  # nosemgrep
                    (self.decode_bsz, 1, 1), dtype=np.int64
                )
            }
            if self.return_pdfs:
                self.decode_next_tokens["probs"] = np.zeros(  # nosemgrep
                    (self.decode_bsz, 1, self.vocab_size),
                    dtype=np.float32,
                )
        else:
            self.decode_next_tokens = None
        self.prefill_logits = dict(
            logits=np.empty(
                (self.prefill_bsz, 1, self.vocab_size), dtype=self.logits_dtype
            )
        )
        self.batch_prefill_logits = np.empty(
            (self.decode_bsz, self.vocab_size), dtype=self.logits_dtype
        )
        if self.num_logits_to_keep is not None:
            self.is_spec_decode_target_model = True
            configured_decode_ks = list(self.decode_ks)
            session_decode_ks = self._decode_ks_from_session()
            self._warn_on_decode_k_mismatch(configured_decode_ks, session_decode_ks)
            self.decode_ks = session_decode_ks
            self.active_k = self.decode_ks[-1]

            for _k in self.decode_ks:
                if _k not in self.decode_batch_inputs_by_k:
                    self.decode_batch_inputs_by_k[_k] = (
                        self._make_decode_batch_input_for_k(_k)
                    )
                if _k not in self.decode_logits_by_k:
                    _mdt = _k + 1
                    self.decode_logits_by_k[_k] = dict(
                        logits=np.empty(
                            (self.decode_bsz, _mdt, self.vocab_size),
                            dtype=np.float32,
                        )
                    )
                if _k not in self.decode_num_logits_buffer_by_k:
                    self.decode_num_logits_buffer_by_k[_k] = dict(
                        num_logits_to_keep=np.empty((_k + 1, 1), dtype=np.int64)
                    )

            self.decode_logits = self.decode_logits_by_k[self.decode_ks[-1]]
            self.decode_num_logits_buffer = self.decode_num_logits_buffer_by_k[
                self.decode_ks[-1]
            ]
            self.prefill_num_logits_buffer = dict(
                num_logits_to_keep=np.empty((1, 1), dtype=np.int64)
            )
        if "block_table" in self.session.input_names:
            for decode_inputs in self.decode_batch_inputs_by_k.values():
                decode_inputs["block_table"] = np.full(
                    (self.decode_bsz, self.num_gpu_blocks_per_batch),
                    np.iinfo(np.int64).max,
                    dtype=np.int64,
                )
                decode_inputs["slot_id"] = np.zeros((self.decode_bsz,), dtype=np.int64)
        # CCL state for disaggregated prefill: dict keyed by exec-object slot id, value
        # is the bucket currently in flight on that slot (0 = idle). Used by
        # _run_pipeline_prefill to pick one CCL per batch =
        # max(needed-by-this-batch, max-in-flight).
        if self.disagg_producer_en and self.comp_ctx_lengths_prefill:
            prefill_start = self.session.decode_num_execObj
            self.active_ccl: dict[int, int] = {
                i: 0
                for i in range(
                    prefill_start,
                    prefill_start + self.session.prefill_num_execObj,
                )
            }
        if "batch_index" in self.session.input_names:
            self.ignore_batch_index = False
        else:
            self.ignore_batch_index = True
            for _decode_inputs in self.decode_batch_inputs_by_k.values():
                _decode_inputs.pop("batch_index", None)
        if self.disagg_producer_en:
            self.decode_bsz = 0

    def get_allowed_seqlens(self):
        allowed_seqlens = []
        # Use the binding index of "input_ids"
        input_ids_idx = self.session.binding_index_map.get("input_ids", 1)
        for allowed_shape in self.session.allowed_shapes:
            allowed_seqlens.append(allowed_shape[input_ids_idx][1][1])
        return allowed_seqlens

    @property
    def kv_cache_info(self) -> list[tuple]:
        # [(kv_shape, kv_type, kv_size, kv_kind)]
        return self.session.kv_cache_info

    def _validate_context_kv_bindings(self) -> None:
        if not getattr(self, "dflash_context_kv", False):
            return
        expected = self._context_target_cache_count
        if self.disagg_producer_en:
            expected += self._context_draft_cache_count
        if len(self.kv_cache_info) != expected:
            role = (
                "prefill with appended draft KV"
                if self.disagg_producer_en
                else "target-only decode"
            )
            raise ValueError(
                f"Context-KV requires a {role} QPC with {expected} cache bindings; "
                f"got {len(self.kv_cache_info)}. Supply a matching QPC or compile one."
            )

    def _get_binding_shapes(self, name: str, is_input: bool = True):
        # Prefer logical specialization shapes over potentially flattened bindings.
        shapes = self.session.get_bindings_shapes([name]).get(name, [])
        if not shapes and (
            info := self.get_io_shape_and_dtype(name, is_input=is_input)
        ):
            shapes = [info[0]]
        return shapes

    def _get_tlm_hidden_size(self) -> int:
        """Read the fixed feature width from logical hidden-state output shapes."""
        shapes = self._get_binding_shapes(self.tlm_hidden_states_name, is_input=False)
        if not shapes:
            raise ValueError("Target QPC is missing target hidden states.")
        if any(len(s) != 3 for s in shapes) or len({s[-1] for s in shapes}) != 1:
            raise ValueError("Target hidden states require a fixed feature width.")
        return shapes[0][-1]

    @property
    def native_kv_cache_info(self) -> list[tuple]:
        native_info = []
        for index, (kv_shape, kv_type, kv_size, kv_kind) in enumerate(
            self.kv_cache_info
        ):
            if kv_kind in (KVCacheKind.FA, KVCacheKind.MSA, KVCacheKind.INDEX):
                heads = 1 if kv_kind == KVCacheKind.INDEX else self.native_kv_heads
                if (
                    getattr(self, "dflash_context_kv", False)
                    and index >= self._context_target_cache_count
                ):
                    heads = self._context_draft_heads
                kv_shape = (kv_shape[0], heads, self.ctx_len) + tuple(kv_shape[3:])
            native_info.append((kv_shape, kv_type, kv_size, kv_kind))
        return native_info

    def get_io_shape_and_dtype(
        self, buffer_name: str, is_input: bool = True
    ) -> tuple[list, np.dtype, int] | None:
        from .qaic_session_np import aic_to_np_dtype_mapping

        if is_input and buffer_name not in self.session.input_names:
            return None
        if not is_input and buffer_name not in self.session.output_names:
            return None
        binding = self.session.bindings[self.session.binding_index_map[buffer_name]]
        return (
            list(binding.dims),
            aic_to_np_dtype_mapping[binding.type],
            binding.size,
        )

    def _kv_handoff(
        self,
        batch_indices: list[int],
        kv_caches: list[list[np.ndarray]],
        penalty_token_ids: list[tuple[list[int], list[int]]] | None = None,
    ):
        decode_index = self.decode_execObj_idx
        if self.include_sampler:
            self._ods_handoff_buffers.clear()
        for row, bidx in enumerate(batch_indices):
            if kv_caches[bidx] is not None and len(kv_caches[bidx]) > 0:
                # Prompt features travel with KV but are not target-device KV bindings.
                target_kv = (
                    kv_caches[bidx][:-1] if self.dflash_disagg else kv_caches[bidx]
                )
                if getattr(self, "dflash_context_kv", False):
                    target_kv = kv_caches[bidx][: len(self.kv_cache_info)]
                assert len(self.kv_cache_info) == len(target_kv), (
                    "KV buffer count mismatch"
                )
                resharded = False
                for buff_idx in range(len(target_kv)):
                    buf = target_kv[buff_idx]
                    kv_kind = self.kv_cache_info[buff_idx][3]
                    target_heads = self.kv_cache_info[buff_idx][0][1]
                    # reshard the CP=1 prefill KV into the
                    # decode QPC's CP=cp layout (cp derived from the
                    # head-axis ratio). Only validated for MiniMax M3.
                    if self.session._is_minimax_m3:
                        if buf.size == 0 or target_heads == buf.shape[1]:
                            continue
                        resharded = True
                        if kv_kind == KVCacheKind.INDEX:
                            assert self.index_block_size is not None, (
                                "index_block_size required for INDEX KV resharding"
                            )
                            cp = target_heads // buf.shape[1]
                            real_len = buf.shape[2]
                            head_dim = buf.shape[-1]
                            granularity = cp * self.index_block_size
                            # CP=1 -> CP=cp reshard requires an exact multiple to
                            # split evenly across cp decode workers, and into
                            # whole index_block_size blocks.
                            padded_len = -(-real_len // granularity) * granularity
                            if padded_len > real_len:
                                buf = np.pad(
                                    buf,
                                    [
                                        (0, 0),
                                        (0, 0),
                                        (0, padded_len - real_len),
                                        (0, 0),
                                    ],
                                )
                            target_kv[buff_idx] = index_cp1_to_cpn(
                                buf, cp, self.index_block_size, padded_len, head_dim
                            )
                        elif kv_kind in (KVCacheKind.FA, KVCacheKind.MSA):
                            cp = target_heads // buf.shape[1]
                            real_len = buf.shape[2]
                            head_dim = buf.shape[-1]
                            granularity = cp
                            # CP=1 -> CP=cp reshard requires an exact multiple to
                            # split evenly across cp decode workers.
                            padded_len = -(-real_len // granularity) * granularity
                            if padded_len > real_len:
                                buf = np.pad(
                                    buf,
                                    [
                                        (0, 0),
                                        (0, 0),
                                        (0, padded_len - real_len),
                                        (0, 0),
                                    ],
                                )
                            kv_heads = buf.shape[1]
                            target_kv[buff_idx] = attention_cp1_to_cpn(
                                buf, cp, kv_heads, padded_len // cp, head_dim
                            )
                    elif (
                        kv_kind == KVCacheKind.FA
                        and buf.size > 0
                        and target_heads != buf.shape[1]
                    ):
                        # broadcast MLA buffers across num heads (zero-copy)
                        assert buf.shape[1] == 1, (
                            f"MLA KV head expansion expects num_heads=1 in received "
                            f"buffer, got {buf.shape[1]} (shape={buf.shape})"
                        )
                        target_kv[buff_idx] = np.broadcast_to(
                            buf, (buf.shape[0], target_heads) + buf.shape[2:]
                        )

                # Update kv cache setDataWith
                slicing_spec_handle = None
                if resharded:
                    # build a spec from each buffer's own real post-handoff shape/name
                    buf_dict = dict(
                        zip(
                            [name for name, _ in self.session.decode_buff_map],
                            target_kv,
                            strict=True,
                        )
                    )
                    slicing_spec_handle = (
                        self.session.build_slicing_spec_handle_from_buffers(buf_dict)
                    )
                _ = self.session.set_data_for_kv_handoff(
                    target_kv,
                    [("batch_index", bidx), ("ctx_start", 0)],
                    self.session.decode_buff_map,
                    self.decode_execObj_idx or 0,
                    slicing_spec_handle=slicing_spec_handle,
                )
            if self.include_sampler and penalty_token_ids is not None:
                # Rebuild this consumer slot's [full_batch_size, vocab] history:
                # repetition includes prompt IDs; presence includes outputs only.
                prompt_ids, output_ids = penalty_token_ids[row]
                for name, token_ids in (
                    ("past_repetition_penalty_buffer", prompt_ids + output_ids),
                    ("past_presence_penalty_buffer", output_ids),
                ):
                    info = self.get_io_shape_and_dtype(name)
                    if info is None:
                        raise ValueError(f"ODS decode QPC is missing {name}.")
                    dims, dtype, _ = info
                    if len(dims) != 2 or not 0 <= bidx < dims[0]:
                        raise ValueError(f"Invalid ODS penalty slot {bidx} for {name}.")
                    if any(t < 0 or t >= dims[1] for t in token_ids):
                        raise ValueError(
                            "ODS penalty history contains an invalid token ID."
                        )
                    buffer = np.zeros((1, dims[1]), dtype=dtype)  # nosemgrep
                    buffer[0, token_ids] = 1
                    # setDataWithSlices borrows these buffers until decode completes.
                    self._ods_handoff_buffers.append(buffer)
                    self.session.set_data_for_repetition_penalty(
                        [buffer],
                        [("batch_index", int(bidx))],
                        decode_index,
                        buffer_name=name,
                    )
        return

    def _run_pipeline_prefill(
        self,
        input_ids: np.ndarray,
        positions: np.ndarray,
        batch_indices: np.ndarray,
        prefill_cum_sum: np.ndarray,
        pending_exec_queue: Queue,
        kv_caches: list[list[np.ndarray]],
        prefill_is_partial: list[bool],
        lora_ids: list[int] | None = None,
        callback: Callable | None = None,
        mm_kwargs_list: list[dict] | None = None,
        logits: np.ndarray | None = None,
        block_table: np.ndarray | None = None,
        slot_id: np.ndarray | None = None,
        num_prompt_tokens_prefill: np.ndarray | None = None,
    ):
        # set qpc prefill state
        if self.last_decode:
            self.last_decode = False

        if self.dflash_disagg:
            assert logits is not None
            scratch = self._prefill_hidden_scratch
            context_kv = getattr(self, "dflash_context_kv", False)
            assert scratch is not None or context_kv
            if not self._dflash_pipeline_buffers:
                self._dflash_pipeline_buffers = [
                    {
                        **(
                            {self.tlm_hidden_states_name: np.empty_like(scratch)}
                            if not context_kv
                            else {}
                        ),
                        "logits": np.empty_like(logits[:1]),
                    }
                    for _ in range(self.session.prefill_num_execObj)
                ]
                if "image_idx_output" in self.session.output_names:
                    for buffers in self._dflash_pipeline_buffers:
                        buffers["image_idx_output"] = np.empty((1, 1), dtype=np.int64)

        # One CCL bucket for the batch, keyed off each request's TOTAL prompt
        # length (final position) so every chunk of a request keeps one bucket
        # across steps — positions.max() would only see the current chunk.
        # Bumped to the max of what's currently in flight on prefill exec-object
        # slots so all simultaneously-in-flight chunks share one CCL.
        comp_ctx_val = None
        chosen_ccl = 0
        if self.comp_ctx_lengths_prefill is not None:
            assert num_prompt_tokens_prefill is not None
            assert self.list_of_comp_ctx_lengths is not None
            batch_max_position = int(num_prompt_tokens_prefill.max()) - 1
            chosen_ccl = self.comp_ctx_lengths_prefill[-1]
            for ccl in self.comp_ctx_lengths_prefill:
                if batch_max_position < ccl:
                    chosen_ccl = ccl
                    break
            chosen_ccl = max(chosen_ccl, max(self.active_ccl.values()))
            comp_ctx_val = self.list_of_comp_ctx_lengths[chosen_ccl]

        # Remove the oldest batch if all of its execObjs have completed.
        while (
            self.pending_prefill_batch_queues
            and self.pending_prefill_batch_queues[0].empty()
        ):
            self.pending_prefill_batch_queues.popleft()
        # Track this batch so a later chunk with no free execObj can wait on it.
        self.pending_prefill_batch_queues.append(pending_exec_queue)

        idx_start = 0
        for index, idx_end in enumerate(prefill_cum_sum):
            # extract indices of specific request
            iids = input_ids[idx_start:idx_end]
            pids = positions[..., idx_start:idx_end]
            idx_start = idx_end
            # concatenate to multiple of `self.prefill_seq_len`
            # to avoid reading/writing KV$ on `num_pads` tokens
            n_prompt_tokens = iids.shape[-1]
            if (remainder := n_prompt_tokens % self.prefill_seq_len) > 0:
                num_pads = self.prefill_seq_len - remainder
                if self.uses_mrope:
                    pad = self.pad[:, :num_pads]
                    iids = np.concatenate([iids, pad[0]], dtype=np.int64)
                    pids = np.concatenate([pids, pad], dtype=np.int64, axis=1)
                else:
                    pad = self.pad[:num_pads]
                    iids = np.concatenate([iids, pad], dtype=np.int64)
                    pids = np.concatenate([pids, pad], dtype=np.int64)

            # create chunk inputs
            chunk_inputs = dict()
            batch_index = batch_indices[index]
            chunk_inputs["batch_index"] = batch_indices[index : index + 1].reshape(1, 1)
            if (
                self.dflash_disagg
                and not getattr(self, "dflash_context_kv", False)
                and pids.reshape(-1)[0] == 0
            ):
                assert num_prompt_tokens_prefill is not None
                assert self._prefill_hidden_scratch is not None
                # Partial scheduler steps keep their features until the final chunk.
                shape = (
                    int(num_prompt_tokens_prefill[index]),
                    self.tlm_hidden_size,
                )
                self._dflash_prefill_hidden[batch_index] = np.zeros(
                    shape, dtype=self._prefill_hidden_scratch.dtype
                )
            if lora_ids is not None:
                chunk_inputs["lora_ids"] = lora_ids
            if mm_kwargs_list and (mm_kwargs := mm_kwargs_list[index]):
                chunk_inputs.update(mm_kwargs)

            # chunk the request
            image_offsets = None
            if self.dflash_disagg and "image_idx" in chunk_inputs:
                image_token_id = getattr(self.config, "image_token_id", None)
                if image_token_id is None:
                    raise ValueError("DFlash image cursors require image_token_id.")
                image_offsets = np.concatenate(
                    ([0], np.cumsum(iids == image_token_id, dtype=np.int64))
                )
            n_chunks: int = iids.shape[-1] // self.prefill_seq_len
            assert n_chunks > 0
            for chunk in range(n_chunks):
                if self.dflash_disagg:
                    # Each in-flight chunk owns its bindings until completion.
                    chunk_inputs = dict(chunk_inputs)
                last_chunk = False
                lower_idx = int(chunk * self.prefill_seq_len)
                upper_idx = int((chunk + 1) * self.prefill_seq_len)
                if image_offsets is not None:
                    # Pipeline chunks cannot wait on the previous image cursor output.
                    chunk_inputs["image_idx"] = np.array(
                        [[image_offsets[lower_idx]]], dtype=np.int64
                    )
                if chunk + 1 == n_chunks and not prefill_is_partial[index]:
                    last_chunk = True
                chunk_inputs["input_ids"] = iids[lower_idx:upper_idx].reshape(
                    1, self.prefill_seq_len
                )
                # Reconstruct mm_token_type_ids per chunk from input_ids.
                # mm_token_type_ids is a binary mask: 1 at image-token positions,
                # 0 elsewhere. It is initialised as zeros((1,1)) from
                # default_mm_kwargs before the chunk loop. Each chunk must
                # receive a (1, prefill_seq_len) mask derived from that chunk's
                # input_ids so the QPC knows which tokens to replace with
                # vision_embeds. Without this every chunk gets zeros((1,1)) and
                # the QPC treats all tokens as text, ignoring vision_embeds.
                if "mm_token_type_ids" in chunk_inputs:
                    image_token_id = getattr(self.config, "image_token_id", None)
                    if image_token_id is not None:
                        chunk_inputs["mm_token_type_ids"] = (
                            chunk_inputs["input_ids"] == image_token_id
                        ).astype(np.int64)
                if self.uses_mrope:
                    chunk_inputs["position_ids"] = pids[:, lower_idx:upper_idx].reshape(
                        4, 1, self.prefill_seq_len
                    )
                else:
                    chunk_inputs["position_ids"] = pids[lower_idx:upper_idx].reshape(
                        1, self.prefill_seq_len
                    )

                if (
                    last_chunk
                    and self.dflash_disagg
                    and getattr(self, "dflash_hybrid", False)
                ):
                    # The consumer verifies this token against the transferred prefix.
                    chunk_inputs["position_ids"] = chunk_inputs["position_ids"].copy()
                    chunk_inputs["position_ids"][
                        ..., n_prompt_tokens - lower_idx - 1
                    ] = -1

                if self.comp_ctx_lengths_prefill is not None:
                    # Single batch-wide bucket chosen before the loop; held constant.
                    if comp_ctx_val is not None:
                        chunk_inputs["comp_ctx_lengths"] = comp_ctx_val
                    # TODO: Workaround for CCL—LRT requires a buffer matching
                    # logits shape.
                    if logits is not None:
                        chunk_inputs["logits"] = logits[index : index + 1]

                if block_table is not None and slot_id is not None:
                    chunk_inputs["block_table"] = block_table[
                        index : index + 1
                    ].reshape(1, self.num_gpu_blocks_per_batch)
                    chunk_inputs["slot_id"] = slot_id[index : index + 1]

                if self.session.prefill_available_exec_objs.empty():
                    if callback:
                        callback()
                    logger.debug(
                        "All execObjs allocated; waiting for pending execObj "
                        "completion."
                    )
                    # Oldest in-flight chunk is the head of the oldest batch's queue;
                    # waiting on it keeps the pipeline running.
                    if self.pending_prefill_batch_queues[0].empty():
                        self.pending_prefill_batch_queues.popleft()
                    eid = self.pending_prefill_batch_queues[0].get(timeout=120)
                    self.complete_inf(eid, True)
                if self.dflash_disagg:
                    buffers = self._dflash_pipeline_buffers.pop()
                    if "num_logits_to_keep" in self.session.input_names:
                        chunk_inputs.update(self.prefill_num_logits_buffer or {})
                    chunk_inputs.update(buffers)
                # Submit Chunk to LRT Queue
                handoff = kv_caches[batch_index] if last_chunk else None
                if (
                    self.dflash_disagg
                    and not getattr(self, "dflash_context_kv", False)
                    and handoff is not None
                ):
                    handoff = handoff[:-1]
                exec_obj_idx = self.session.np_run_pipeline(
                    inputs=chunk_inputs,
                    last_chunk=last_chunk,
                    kv_cache_buffers=handoff,
                )
                if self.dflash_disagg:
                    self._dflash_pipeline_pending[exec_obj_idx] = (
                        chunk_inputs,
                        logits[index : index + 1],
                        kv_caches[batch_index][-1]
                        if last_chunk and not getattr(self, "dflash_context_kv", False)
                        else None,
                        buffers,
                    )
                if self.comp_ctx_lengths_prefill is not None:
                    # Record the bucket this slot is now running so future
                    # batches can fold it into max(active_ccl.values()).
                    self.active_ccl[exec_obj_idx] = chosen_ccl
                time.sleep(0.01)
                pending_exec_queue.put(exec_obj_idx)
        # wait for all chunks to finish
        if not self.use_async_scheduling:
            while not pending_exec_queue.empty():
                exec_obj_idx = pending_exec_queue.get(timeout=120)
                if callback:
                    callback()
                self.complete_inf(exec_obj_idx, True)
        elif callback:
            # async path: free shm buffers, overlapping cleanup with device execution
            callback(self.stages)

        return

    def num_prefill_chunks(self, prefill_cum_sum: np.ndarray) -> int:
        """Total TLM prefill chunks (ceil per request) for DFlash hidden buffers."""
        tok_start = 0
        total = 0
        for tok_end in prefill_cum_sum:
            n = int(tok_end) - tok_start
            total += -(-n // self.prefill_seq_len)
            tok_start = int(tok_end)
        return total

    def _run_prefill(
        self,
        input_ids: np.ndarray,
        positions: np.ndarray,
        batch_indices: np.ndarray,
        prefill_cum_sum: np.ndarray,
        pending_exec_queue: Queue,
        logits: np.ndarray | None,
        lora_ids: np.ndarray | None = None,
        mm_kwargs_list: list[dict] | None = None,
        tlm_prefill_hidden_chunks: list[np.ndarray] | None = None,
        sampling_params: dict[str, np.ndarray] | None = None,
        prefill_output_offset: int = 0,
        block_table: np.ndarray | None = None,
        slot_id: np.ndarray | None = None,
    ) -> np.ndarray:
        # perform prefill (only prefill_bsz=1 is supported)
        idx_start = 0
        # DFlash: global chunk counter into the per-chunk hidden-state buffers.
        _dflash_chunk_idx = 0
        for i, idx_end in enumerate(prefill_cum_sum):
            # A new prompt must not inherit the previous request's staged prefix.
            if getattr(self, "dflash_hybrid", False):
                self._dflash_prefix_positions[:, batch_indices[i]] = -1
            # extract indices of specific request
            iids = input_ids[idx_start:idx_end]
            pids = positions[..., idx_start:idx_end]
            idx_start = idx_end
            # concatenate to multiple of `self.prefill_seq_len`
            # to avoid reading/writing KV$ on `num_pads` tokens
            n_prompt_tokens = iids.shape[-1]
            if (remainder := n_prompt_tokens % self.prefill_seq_len) > 0:
                num_pads = self.prefill_seq_len - remainder
                if self.uses_mrope:
                    pad = self.pad[:, :num_pads]
                    iids = np.concatenate([iids, pad[0]], dtype=np.int64)
                    pids = np.concatenate([pids, pad], dtype=np.int64, axis=1)
                else:
                    pad = self.pad[:num_pads]
                    iids = np.concatenate([iids, pad], dtype=np.int64)
                    pids = np.concatenate([pids, pad], dtype=np.int64)

            if self.config.model_type == "whisper":
                # A hack for using Whisper model with OpenAI's audio.transcriptions API
                # vLLM does not allow prefill chunking for encoder-decoder model,
                # and currently QEff only supports seq_len=1.
                iids = np.full(
                    (1, self.prefill_seq_len), self.config.decoder_start_token_id
                )
                pids = pids[..., : self.prefill_seq_len]

            # create chunk inputs
            chunk_inputs = dict()
            if not self.ignore_batch_index:
                batch_index = batch_indices[i : i + 1].reshape(1, 1)
                chunk_inputs["batch_index"] = batch_index
            if lora_ids is not None:
                lora_index = lora_ids[i : i + 1].reshape(1, 1)
                chunk_inputs["lora_ids"] = lora_index
            if mm_kwargs_list and (mm_kwargs := mm_kwargs_list[i]):
                chunk_inputs.update(mm_kwargs)
            if self.include_sampler:
                chunk_inputs.update(cast(dict[str, np.ndarray], sampling_params))
                # Prefill handles one request per call; select its sampler row.
                for key in (
                    "temperatures",
                    "top_ks",
                    "top_ps",
                    "min_ps",
                    "repetition_penalties",
                    "presence_penalties",
                ):
                    chunk_inputs[key] = chunk_inputs[key][i : i + 1]
                chunk_inputs["random_numbers"] = chunk_inputs["random_numbers"][
                    i : i + 1
                ]
            if block_table is not None and slot_id is not None:
                chunk_inputs["block_table"] = block_table[i : i + 1].reshape(
                    1, self.num_gpu_blocks_per_batch
                )
                chunk_inputs["slot_id"] = slot_id[i : i + 1]
            if (
                getattr(self, "is_dflash_vlm", False)
                and "image_idx_output" in chunk_inputs
            ):
                # Keep a private buffer for input/output swapping so device
                # writes cannot modify the shared initial image index.
                chunk_inputs["image_idx"] = chunk_inputs["image_idx"].copy()
            # chunk the request
            n_chunks: int = iids.shape[-1] // self.prefill_seq_len

            if logits is not None and not self.include_sampler:
                chunk_inputs["logits"] = logits[i : i + 1]

            prefill_ccl_id = 0
            for chunk in range(n_chunks):
                lower_idx = int(chunk * self.prefill_seq_len)
                upper_idx = int((chunk + 1) * self.prefill_seq_len)
                chunk_inputs["input_ids"] = iids[lower_idx:upper_idx].reshape(
                    1, self.prefill_seq_len
                )
                if self.include_sampler:
                    next_tokens = np.zeros(  # nosemgrep
                        (self.prefill_bsz, 1, 1), dtype=np.int64
                    )
                    chunk_inputs["next_tokens"] = next_tokens
                    if self.return_pdfs:
                        probs = np.zeros(  # nosemgrep
                            (self.prefill_bsz, 1, self.vocab_size),
                            dtype=np.float32,
                        )
                        chunk_inputs["probs"] = probs
                    chunk_inputs["last_accepted_output_tokens"] = chunk_inputs[
                        "input_ids"
                    ]
                # Reconstruct mm_token_type_ids from input_ids: positions where
                # input_ids == image_token_id get value 1, all others get 0.
                # This tells the decoder which tokens are image embeddings.
                if "mm_token_type_ids" in chunk_inputs:
                    image_token_id = getattr(self.config, "image_token_id", None)
                    if image_token_id is not None:
                        chunk_inputs["mm_token_type_ids"] = (
                            chunk_inputs["input_ids"] == image_token_id
                        ).astype(np.int64)
                if self.uses_mrope:
                    chunk_inputs["position_ids"] = pids[:, lower_idx:upper_idx].reshape(
                        4, 1, self.prefill_seq_len
                    )
                else:
                    chunk_inputs["position_ids"] = pids[lower_idx:upper_idx].reshape(
                        1, self.prefill_seq_len
                    )
                if self.comp_ctx_lengths_prefill is not None:
                    assert self.list_of_comp_ctx_lengths is not None
                    prefill_ccl = self.comp_ctx_lengths_prefill[0]
                    for j in range(prefill_ccl_id, len(self.comp_ctx_lengths_prefill)):
                        if (
                            chunk_inputs["position_ids"].max()
                            < self.comp_ctx_lengths_prefill[j]
                        ):
                            prefill_ccl_id, prefill_ccl = (
                                j,
                                self.comp_ctx_lengths_prefill[j],
                            )
                            break
                    chunk_inputs["comp_ctx_lengths"] = self.list_of_comp_ctx_lengths[
                        prefill_ccl
                    ]

                if "num_logits_to_keep" in self.session.input_names:
                    # SpD target QPC: prefill keeps 1 logit (last token
                    # position).
                    chunk_inputs["num_logits_to_keep"] = np.array([[1]], dtype=np.int64)

                # DFlash: bind per-chunk hidden-states output buffers for the DLM.
                if tlm_prefill_hidden_chunks is not None:
                    chunk_inputs[self.tlm_hidden_states_name] = (
                        tlm_prefill_hidden_chunks[_dflash_chunk_idx]
                    )
                    _dflash_chunk_idx += 1
                elif self._prefill_hidden_scratch is not None:
                    chunk_inputs[self.tlm_hidden_states_name] = (
                        self._prefill_hidden_scratch
                    )

                if self.session.prefill_available_exec_objs.empty():
                    logger.debug(
                        "All execObjs allocated; waiting for pending execObj "
                        "completion."
                    )
                    eid = pending_exec_queue.get()
                    self.session.complete_inf(eid, True)
                exec_obj_idx = self.session.np_run(chunk_inputs, is_prefill=True)
                logger.debug("Ran prefill on %s", exec_obj_idx)
                if not self.use_async_scheduling:
                    self.session.complete_inf(exec_obj_idx, True)
                    if (
                        getattr(self, "is_dflash_vlm", False)
                        and "image_idx_output" in chunk_inputs
                    ):
                        # Reuse the completed output as the next input without
                        # copying data or aliasing input and output storage.
                        chunk_inputs["image_idx"], chunk_inputs["image_idx_output"] = (
                            chunk_inputs["image_idx_output"],
                            chunk_inputs["image_idx"],
                        )
                    if self.include_sampler and self.decode_next_tokens is not None:
                        # Merge after completion so decode cannot overwrite prefill.
                        self.decode_next_tokens.setdefault(
                            "_prefill_sources", []
                        ).append(
                            (
                                prefill_output_offset + i,
                                chunk_inputs["next_tokens"],
                            )
                        )
                        if self.return_pdfs:
                            self.decode_next_tokens.setdefault(
                                "_prefill_probs_sources", []
                            ).append(
                                (
                                    prefill_output_offset + i,
                                    chunk_inputs["probs"],
                                )
                            )
                else:
                    if self.include_sampler and self.decode_next_tokens is not None:
                        self.decode_next_tokens.setdefault(
                            "_prefill_sources", []
                        ).append(
                            (prefill_output_offset + i, chunk_inputs["next_tokens"])
                        )
                        if self.return_pdfs:
                            self.decode_next_tokens.setdefault(
                                "_prefill_probs_sources", []
                            ).append((prefill_output_offset + i, chunk_inputs["probs"]))
                    time.sleep(0.01)
                    pending_exec_queue.put(exec_obj_idx)

        return

    def _make_decode_batch_input_for_k(self, k: int) -> dict:
        """Create a per-K decode input dict with sequence length ``k + 1``."""
        mdt = k + 1
        d: dict = {
            "input_ids": np.zeros((self.decode_bsz, mdt), dtype=np.int64),
            "position_ids": np.full((self.decode_bsz, mdt), -1, dtype=np.int64),
            "batch_index": np.arange(self.decode_bsz, dtype=np.int64).reshape(-1, 1),
        }
        if self.lora_mode:
            d["lora_ids"] = np.arange(self.decode_bsz, dtype=np.int64).reshape(-1, 1)
        return d

    def _run_decode(
        self,
        input_ids: np.ndarray,
        positions: np.ndarray,
        batch_indices: np.ndarray,
        logits: np.ndarray | None,
        lora_ids: np.ndarray | None = None,
        sampling_params: dict[str, np.ndarray] | None = None,
        block_table: np.ndarray | None = None,
        slot_id: np.ndarray | None = None,
        callback: Callable | None = None,
        dflash_decode_hidden_buf: np.ndarray | None = None,
    ) -> None:
        hybrid = getattr(self, "dflash_hybrid", False)
        # Use the per-step K set by QaicModelRunner. Falls back to max K so
        # the method is callable without a runner (e.g., unit tests).
        current_k = self.active_k
        mdt = current_k + 1
        num_decodes = input_ids.shape[0] // mdt
        batch_inputs = self.decode_batch_inputs_by_k[current_k]
        decode_ids = batch_inputs["input_ids"]
        decode_positions = batch_inputs["position_ids"]
        prefix_len = mdt if hybrid else 0
        if hybrid:
            # Fill the preallocated replay half; verification goes in the suffix.
            # Prefix positions already mask unaccepted tokens with -1.
            batch_indices = np.asarray(batch_indices[:num_decodes], dtype=np.int64)
            self._dflash_decode_slots = batch_indices.copy()
            for row, slot in enumerate(batch_indices):
                decode_ids[row, :prefix_len] = self._dflash_prefix_ids[slot]
                decode_positions[:, row, :prefix_len] = self._dflash_prefix_positions[
                    :, slot
                ]
        decode_ids[:num_decodes, prefix_len:] = input_ids.reshape(num_decodes, mdt)
        if self.uses_mrope:
            # positions shape: (4, num_decodes * mdt) -> (4, num_decodes, mdt)
            decode_positions[:, :num_decodes, prefix_len:] = positions.reshape(
                4, num_decodes, mdt
            )
        else:
            decode_positions[:num_decodes, prefix_len:] = positions.reshape(
                num_decodes, mdt
            )
        if logits is not None and not self.include_sampler:
            batch_inputs["logits"] = logits
        # DFlash: capture TLM decode hidden states for the DLM.
        hidden_buf = self._dflash_decode_hidden if hybrid else dflash_decode_hidden_buf
        if hidden_buf is not None:
            batch_inputs[self.tlm_hidden_states_name] = hidden_buf
        if num_decodes < self.decode_bsz:
            batch_inputs["input_ids"][num_decodes:] = -1
            batch_inputs["position_ids"][..., num_decodes:, :] = -1

        if not self.ignore_batch_index:
            batch_inputs["batch_index"][:num_decodes, 0] = batch_indices
            if num_decodes < self.decode_bsz:
                batch_inputs["batch_index"][num_decodes:] = UINT16_MAX

        if lora_ids is not None:
            batch_inputs["lora_ids"][:num_decodes] = lora_ids.reshape(num_decodes, 1)
            if num_decodes < self.decode_bsz:
                batch_inputs["lora_ids"][num_decodes:] = -1

        if block_table is not None and slot_id is not None:
            batch_inputs["block_table"][:num_decodes] = block_table[:num_decodes]
            batch_inputs["slot_id"][:num_decodes] = slot_id[:num_decodes]
            if num_decodes < self.decode_bsz:
                batch_inputs["block_table"][num_decodes:] = np.iinfo(np.int64).max
                batch_inputs["slot_id"][num_decodes:] = 0

        if (
            self.is_spec_decode_target_model
            and "num_logits_to_keep" in self.session.input_names
        ):
            batch_inputs.update(self.decode_num_logits_buffer_by_k[current_k])
        if self.include_sampler:
            ods_params = cast(dict[str, np.ndarray], sampling_params)
            ods_outputs = cast(dict[str, np.ndarray], self.decode_next_tokens)
            batch_inputs.update(ods_params)
            batch_inputs["next_tokens"] = ods_outputs["next_tokens"]
            if self.return_pdfs:
                batch_inputs["probs"] = ods_outputs["probs"]
            batch_inputs["last_accepted_output_tokens"] = ods_params.get(
                "last_accepted_output_tokens", batch_inputs["input_ids"]
            )

        if self.comp_ctx_lengths_decode is not None:
            assert self.list_of_comp_ctx_lengths is not None
            max_position_id = decode_positions[..., :num_decodes, :].max().item()
            batch_inputs["comp_ctx_lengths"] = self.list_of_comp_ctx_lengths[
                max(self.list_of_comp_ctx_lengths.keys())
            ]
            for comp_ctx_len in self.comp_ctx_lengths_decode:
                if max_position_id < comp_ctx_len:
                    batch_inputs["comp_ctx_lengths"] = self.list_of_comp_ctx_lengths[
                        comp_ctx_len
                    ]
                    break

        exec_obj_idx = self.session.np_run(batch_inputs, is_prefill=False)
        logger.debug("Ran decode on %s", exec_obj_idx)

        if callback:
            callback()

        if not self.use_async_scheduling:
            self.session.complete_inf(exec_obj_idx, is_prefill=False)
        if hybrid:
            # QEfficient right-aligns logits for a partial verification suffix.
            valid_counts = (decode_positions[0, :num_decodes, prefix_len:] >= 0).sum(
                axis=1
            )
            for row, count in enumerate(valid_counts):
                if 0 < count < mdt:
                    logits[row, :count] = logits[row, -count:].copy()
            if dflash_decode_hidden_buf is not None:
                # The drafter needs only the new block, not the commit prefix.
                dflash_decode_hidden_buf[:] = self._dflash_decode_hidden[:, prefix_len:]
        return

    def _run_encode(self, prefill_cum_sum, input_ids, positions):
        prompt_lens = np.diff(np.concatenate(([0], prefill_cum_sum))).tolist()
        allowed_seqlens = self.get_allowed_seqlens()
        encode_seq_len = (
            min(sq for sq in allowed_seqlens if int(sq) > max(prompt_lens))
            if allowed_seqlens
            else self.prefill_seq_len
        )
        output_key = "logits" if self.task in ("score", "classify") else "output"

        # Build output buffer - two cases based on output_key.
        if output_key == "logits":
            encode_num_logits_buffer: dict = {
                "logits": np.empty(
                    (self.decode_bsz, getattr(self.config, "num_labels", 1)), np.float32
                )
            }
        else:
            output_shape = (
                (self.decode_bsz, self.hidden_dimension)
                if self.is_qaic_pooler
                else (self.decode_bsz, encode_seq_len, self.hidden_dimension)
            )
            encode_num_logits_buffer = {
                "output": np.empty(output_shape, np.float32),
                **{
                    name: np.empty((self.decode_bsz, self.hidden_dimension), np.float32)
                    for name in self.session.output_names
                    if name != "output"
                },
            }

        self._encode_merged_inputs = {
            "input_ids": np.full(
                (self.decode_bsz, encode_seq_len), 2, dtype=input_ids[0].dtype
            ),
            "attention_mask": np.zeros(
                (self.decode_bsz, encode_seq_len), dtype=input_ids[0].dtype
            ),
        }
        idx_start = 0
        for i, idx_end in enumerate(prefill_cum_sum):
            pl = prompt_lens[i]
            self._encode_merged_inputs["input_ids"][i, :pl] = input_ids[
                idx_start:idx_end
            ]
            self._encode_merged_inputs["attention_mask"][i, :pl] = 1
            idx_start = idx_end

        self.run_encode(
            self._encode_merged_inputs, output_key, encode_num_logits_buffer
        )

        if not self.use_async_scheduling:
            return self._process_encode_output(prefill_cum_sum, prompt_lens, output_key)
        else:
            self._encode_prefill_cum_sum = prefill_cum_sum
            self._encode_prompt_lens = prompt_lens
            self._encode_output_key = output_key
            pending_encode_queue: Queue = Queue()
            pending_encode_queue.put(self.encode_execObj_idx)
            return pending_encode_queue

    def _process_encode_output(
        self,
        prefill_cum_sum: np.ndarray,
        prompt_lens: list[int],
        output_key: str,
    ) -> torch.Tensor:
        """Convert the filled encode output buffer into a torch tensor.

        Called either immediately (sync path) or after complete_inf (async path).
        """
        assert self.encode_num_logits_buffer is not None
        output = self.encode_num_logits_buffer
        assert output is not None, "encode buffer not initialized"
        output_array = output[output_key][: len(prefill_cum_sum)]
        # Decode the raw BF16 carrier before vLLM consumes BF16 outputs.
        output_array = self.session.to_host_array(output_key, output_array)
        output_tensor = torch.tensor(output_array)

        if not self.is_qaic_pooler and output_key != "logits":
            hidden_states = torch.cat(
                [
                    output_tensor[i, : prompt_lens[i]]
                    for i in range(output_tensor.shape[0])
                ],
                dim=0,
            )
            return hidden_states
        else:
            if self.normalize:
                output_tensor = F.normalize(output_tensor, p=2, dim=1)
            if self.softmax:
                output_tensor = F.softmax(output_tensor, dim=1)
        return output_tensor

    def complete_inf(self, index: int, is_prefill: bool):
        """Complete the inference execution for the given execution object index.

        Args:
            index: Index of the execObj.
            is_prefill: True if completing a prefill inference, False for decode.
        """
        self.session.complete_inf(index, is_prefill)
        if is_prefill and self.disagg_producer_en and self.comp_ctx_lengths_prefill:
            # Slot is no longer in flight; drop its CCL so max(active_ccl)
            # reflects only what's still running.
            self.active_ccl[index] = 0

        if is_prefill and self.dflash_disagg:
            pending = self._dflash_pipeline_pending.pop(index, None)
            if pending is not None:
                # Collect features only after completion, before reusing outputs.
                inputs, logits, handoff, buffers = pending
                logits[:] = inputs["logits"]
                if not getattr(self, "dflash_context_kv", False):
                    slot = int(inputs["batch_index"].item())
                    positions = inputs["position_ids"][0].reshape(-1)
                    valid = positions >= 0
                    hidden = self._dflash_prefill_hidden[slot]
                    hidden[positions[valid]] = inputs[self.tlm_hidden_states_name][
                        0, valid
                    ]
                    if handoff is not None:
                        handoff[0, 0, : hidden.shape[0]] = hidden
                        del self._dflash_prefill_hidden[slot]
                self._dflash_pipeline_buffers.append(buffers)

    @property
    def decode_execObj_idx(self) -> int | None:
        return self.session.decode_execObj_idx

    @property
    def async_scheduling_exec_timeout(self) -> int | None:
        return self.session.async_scheduling_exec_timeout

    def run_encode(
        self,
        qpc_inputs: dict,
        output_key: str,
        encode_num_logits_buffer: dict,
    ) -> dict:
        """Run encode (embedding) inference on the QPC.

        The np session maintains two separate exec-object pools: one for prefill
        and one for decode.  Encode is a single-pass forward pass (no KV-cache
        update), so it reuses the prefill pool:
          - np_run(is_prefill=True)  → dequeues an exec object from
            prefill_available_exec_objs
          - complete_inf(is_prefill=True) → returns that exec object back to
            prefill_available_exec_objs after the inference completes

        When async_scheduling is enabled the caller is responsible for calling
        complete_inf later (via complete_all_inf in the model runner), mirroring
        the pattern used by _run_decode.

        Args:
            qpc_inputs: input tensors (e.g. input_ids, attention_mask)
            output_key: key for the output buffer ("output" or "logits")
            encode_num_logits_buffer: output buffer dict; re-registered when
                shape changes
        Returns:
            dict: output buffer dict containing the hidden-state / pooled output
        """
        assert encode_num_logits_buffer is not None, (
            "run_encode requires an output buffer"
        )
        assert output_key is not None
        if (
            self.encode_num_logits_buffer is None
            or encode_num_logits_buffer[output_key].shape
            != self.encode_num_logits_buffer[output_key].shape
        ):
            self.encode_num_logits_buffer = encode_num_logits_buffer

        assert self.encode_num_logits_buffer is not None
        encode_exec_obj_idx = self.session.np_run(
            {**qpc_inputs, **self.encode_num_logits_buffer}
        )

        if not self.use_async_scheduling:
            self.session.complete_inf(encode_exec_obj_idx, is_prefill=True)
        else:
            self.encode_execObj_idx = encode_exec_obj_idx

        assert self.encode_num_logits_buffer is not None
        return self.encode_num_logits_buffer

    def disagg_dummy_run(self):
        """assert prefill and decode work by running dummy inputs

        also creates attention_mask and decode input buffers
        that will be used throughout the lifecycle of worker
        """

        # Prepare dummy run inputs
        if self.session.cluster_id == "prefill":
            if self.uses_mrope:
                # QEfficient requires position ids to be (4, batch_size, seq_len)
                _pids = np.tile(
                    np.full((self.prefill_seq_len), -1, dtype=np.int64).reshape(
                        1, 1, self.prefill_seq_len
                    ),
                    (4, self.prefill_bsz, 1),
                )
            else:
                _pids = np.tile(
                    np.full((self.prefill_seq_len), -1, dtype=np.int64).reshape(
                        1, self.prefill_seq_len
                    ),
                    (self.prefill_bsz, 1),
                )
            prefill_inputs = {
                "input_ids": np.zeros(
                    (self.prefill_bsz, self.prefill_seq_len), dtype=np.int64
                ),
                "position_ids": _pids,
                "batch_index": np.arange(self.prefill_bsz).reshape(-1, 1),
            }
            # TODO: mllama3.2 is currently not supported in v0.15.0
            # if input_info := self.get_io_shape_and_dtype("cross_attention_mask"):
            #     self.is_cross_attention = True
            #     (dims, dtype, _) = input_info
            #     self.prefill_cross_attention_mask = np.zeros(
            #         (dims[0], dims[1], dims[2], dims[3]), dtype=dtype
            #     )
            # else:
            #     self.is_cross_attention = False

            if self.lora_mode:
                prefill_inputs["lora_ids"] = np.arange(self.prefill_bsz).reshape(-1, 1)

            if self.comp_ctx_lengths_prefill is not None:
                prefill_inputs["comp_ctx_lengths"] = np.zeros(
                    self.comp_ctx_lengths_prefill[-1], dtype=np.int64
                )
            self.prefill_batch_inputs = prefill_inputs.copy()

        # Prepare decode inputs
        if self.session.cluster_id == "decode":
            if self.uses_mrope:
                decode_single_inputs = {
                    "input_ids": np.array([[0]]),
                    "position_ids": np.zeros((4, 1, 1), dtype=np.int64),
                }
            else:
                decode_single_inputs = {
                    "input_ids": np.array([[0]]),
                    "position_ids": np.array([[0]]),
                }
            if self.is_spec_decode_target_model:
                decode_single_inputs = dict(
                    input_ids=np.zeros((1, self.num_logits_to_keep), dtype=np.int64),
                    position_ids=np.full(
                        (1, self.num_logits_to_keep), -1, dtype=np.int64
                    ),
                )
            if "batch_index" in self.session.input_names:
                decode_single_inputs["batch_index"] = np.array([[0]])
                self.ignore_batch_index = False
            else:
                self.ignore_batch_index = True

            if self.lora_mode:
                decode_single_inputs["lora_ids"] = np.array([[0]])

            # The dummy decode uses a separate single-request dictionary,
            # so add the paged-attention inputs required by the QPC here as well.
            if "block_table" in self.session.input_names:
                decode_single_inputs["block_table"] = np.full(
                    (1, self.num_gpu_blocks_per_batch),
                    np.iinfo(np.int64).max,
                    dtype=np.int64,
                )
                decode_single_inputs["slot_id"] = np.zeros((1,), dtype=np.int64)

            self.decode_single_inputs = decode_single_inputs
            if getattr(self, "default_mm_kwargs", None):
                for _decode_inputs in self.decode_batch_inputs_by_k.values():
                    _decode_inputs.update(self.default_mm_kwargs)
                    if self.dflash_disagg:
                        if "mm_token_type_ids" in _decode_inputs:
                            _decode_inputs["mm_token_type_ids"] = np.zeros_like(
                                _decode_inputs["input_ids"]
                            )
                        if getattr(self, "dflash_hybrid", False):
                            _decode_inputs["cache_commit"] = np.zeros(
                                (1,), dtype=np.int64
                            )
                        width = _decode_inputs["input_ids"].shape[1]
                        _decode_inputs[self.tlm_hidden_states_name] = np.empty(
                            (self.decode_bsz, width, self.tlm_hidden_size),
                            dtype=self._prefill_hidden_scratch.dtype,
                        )
            self.decode_batch_inputs = self.decode_batch_inputs_by_k[self.decode_ks[-1]]
        # TODO: Clean up
        # self._input_map_chg_needed = "decoder_input_ids" in self.session.input_names
        # # This is a hack for mapping names to qpc input,
        # # will be changed in future releases
        # embeds_name = [
        #     input_name
        #     for input_name in self.session.input_names
        #     if "embeds" in input_name or "image_features" in input_name
        # ]
        # if embeds_name:
        #     self.embeds_name = embeds_name[0]

        # run dummy inputs
        if "logits" in self.session.output_names:
            logger.debug("starting dummy run...")
            if self.session.cluster_id == "prefill":
                logger.info("Running dummy prefill run for %s stages", self.stages)
                bidx = 0
                while bidx < self.session.prefill_num_execObj:
                    if self.uses_mrope:
                        _dummy_pids = np.tile(
                            np.full((self.prefill_seq_len), -1, dtype=np.int64).reshape(
                                1, 1, self.prefill_seq_len
                            ),
                            (4, self.prefill_bsz, 1),
                        )
                    else:
                        _dummy_pids = np.tile(
                            np.full((self.prefill_seq_len), -1, dtype=np.int64).reshape(
                                1, self.prefill_seq_len
                            ),
                            (self.prefill_bsz, 1),
                        )
                    prefill_inputs = {
                        "input_ids": np.zeros(
                            (self.prefill_bsz, self.prefill_seq_len), dtype=np.int64
                        ),
                        "position_ids": _dummy_pids,
                        "batch_index": np.arange(self.prefill_bsz).reshape(-1, 1),
                        "logits": np.empty(
                            (self.prefill_bsz, 1, self.vocab_size)
                            if self.logits_ndim == 3
                            else (self.prefill_bsz, self.vocab_size),
                            dtype=self.logits_dtype,
                        ),
                    }
                    if self.lora_mode:
                        prefill_inputs["lora_ids"] = np.arange(
                            self.prefill_bsz
                        ).reshape(-1, 1)
                    if self.dflash_disagg:
                        if not getattr(self, "dflash_context_kv", False):
                            prefill_inputs[self.tlm_hidden_states_name] = np.empty_like(
                                self._prefill_hidden_scratch
                            )
                        if "num_logits_to_keep" in self.session.input_names:
                            prefill_inputs.update(self.prefill_num_logits_buffer or {})
                    if self.is_multimodal_model and self.default_mm_kwargs:
                        prefill_inputs.update(self.default_mm_kwargs)
                    if "block_table" in self.session.input_names:
                        prefill_inputs["block_table"] = np.full(
                            (1, self.num_gpu_blocks_per_batch),
                            np.iinfo(np.int64).max,
                            dtype=np.int64,
                        )
                        prefill_inputs["slot_id"] = np.zeros(1, dtype=np.int64)
                    KvCache_buff = []
                    for kv_shape, kv_type, _, _ in self.kv_cache_info:
                        _kv_shape = (1,) + kv_shape[1:]
                        KvCache_buff.append(np.empty(shape=_kv_shape, dtype=kv_type))
                    if self.comp_ctx_lengths_prefill is not None:
                        prefill_inputs["comp_ctx_lengths"] = np.zeros(
                            self.comp_ctx_lengths_prefill[-1], dtype=np.int64
                        )
                    exec_obj_idx = self.session.np_run_pipeline(
                        inputs=prefill_inputs,
                        slicing_parameters=None,
                        last_chunk=True,
                        kv_cache_buffers=KvCache_buff,
                    )
                    self.session.complete_inf(exec_obj_idx, is_prefill=True)
                    bidx += 1
                logger.info("Finished dummy prefill run")
            if self.session.cluster_id == "decode":
                logger.info("Running dummy decode run with bsz %s", self.decode_bsz)
                KvCache_buff = []
                for kv_shape, kv_type, _, _ in self.kv_cache_info:
                    KvCache_buff.append(np.empty(shape=kv_shape, dtype=kv_type))

                decode_logits_shape = (
                    (self.decode_bsz, self.max_decode_tokens, self.vocab_size)
                    if self.logits_ndim == 3
                    else (self.decode_bsz, self.vocab_size)
                )
                for _k_buf in self.decode_batch_inputs_by_k.values():
                    self.session.create_output_buffers(
                        _k_buf,
                        decode_logits_shape,
                        self.logits_dtype,
                    )
                if self.comp_ctx_lengths_decode is not None:
                    self.decode_batch_inputs["comp_ctx_lengths"] = np.zeros(
                        self.comp_ctx_lengths_decode[-1], dtype=np.int64
                    )
                if (
                    self.is_spec_decode_target_model
                    and "num_logits_to_keep" in self.session.input_names
                ):
                    self.decode_batch_inputs.update(
                        self.decode_num_logits_buffer_by_k[self.active_k]
                    )
                _ = self.session.set_data_for_kv_handoff(
                    KvCache_buff,
                    [("batch_index", 0), ("ctx_start", 0)],
                    self.session.decode_buff_map,
                    self.decode_execObj_idx,
                )
                exec_obj_idx = self.session.np_run(
                    self.decode_batch_inputs, is_prefill=False
                )
                self.session.complete_inf(exec_obj_idx, is_prefill=False)
                logger.info("Finished dummy decode run with bsz %s", self.decode_bsz)
            logger.debug("finished dummy run")


def _derive_dflash_config(vllm_config) -> None:
    """Derive DFlash metadata into additional_config['dflash_cfg'] (idempotent)."""
    spec_config = vllm_config.speculative_config
    model_type = spec_config.target_model_config.hf_config.model_type
    if model_type not in DFLASH_MODEL_TYPES:
        raise ValueError(
            f"DFlash is not supported for target model type {model_type!r}."
        )
    additional_config = vllm_config.additional_config
    if additional_config is None:
        additional_config = {}
        vllm_config.additional_config = additional_config
    if "dflash_cfg" in additional_config:
        return
    dlm_hf = spec_config.draft_model_config.hf_config
    is_dflash2 = "DFlash2DraftModel" in (getattr(dlm_hf, "architectures", None) or [])
    dflash_section = getattr(dlm_hf, "dflash_config", None)
    if dflash_section is None and hasattr(dlm_hf, "to_dict"):
        dflash_section = dlm_hf.to_dict().get("dflash_config")
    if dflash_section is not None and hasattr(dflash_section, "to_dict"):
        dflash_section = dflash_section.to_dict()
    if not isinstance(dflash_section, dict):
        raise ValueError(
            "DFlash DLM config missing 'dflash_config' section; check the DLM "
            f"checkpoint at '{spec_config.draft_model_config.model}'."
        )
    block_size = getattr(dlm_hf, "block_size", None) or dflash_section.get("block_size")
    target_layer_ids = dflash_section.get("target_layer_ids")
    mask_token_id = dflash_section.get("mask_token_id")
    if block_size is None or target_layer_ids is None or mask_token_id is None:
        raise ValueError(
            "DFlash requires block_size, target_layer_ids and mask_token_id from "
            f"the DLM config; got keys={list(dflash_section)}."
        )
    if spec_config.num_speculative_tokens != block_size - 1:
        raise ValueError(
            f"DFlash requires num_speculative_tokens == DLM block_size - 1, got "
            f"{spec_config.num_speculative_tokens} and block_size {block_size}."
        )
    # Validated here (before the TLM compiles) rather than in the DLM proposer.
    tlm_prefill_seq_len = int(
        (additional_config.get("override_qaic_config") or {}).get("prefill_seq_len", 0)
    )
    if tlm_prefill_seq_len <= 0 or tlm_prefill_seq_len % block_size != 0:
        raise ValueError(
            "DFlash requires a TLM prefill_seq_len that is a positive multiple of "
            f"block_size; got prefill_seq_len={tlm_prefill_seq_len}, "
            f"block_size={block_size}."
        )
    # DFlash2 keeps PR #1472's checkpoint layer-index convention.
    layer_offset = 0 if is_dflash2 else 1
    additional_config["dflash_cfg"] = {
        "block_size": block_size,
        "target_layer_ids": [i + layer_offset for i in target_layer_ids],
        "mask_token_id": mask_token_id,
        "tlm_repo": spec_config.target_model_config.model,
        "tlm_model_type": spec_config.target_model_config.hf_config.model_type,
        "dlm_repo": spec_config.draft_model_config.model,
    }
    if is_dflash2:
        additional_config["dflash_cfg"]["is_dflash2"] = True
        logger.info(
            "QAIC DFlash2 uses argmax drafting; candidate-selector rescoring "
            "is disabled."
        )


def load_qaic_model(
    vllm_config: VllmConfig,
    speculative_model_type: str | None = None,
    raise_on_compile_complete: bool = True,
) -> nn.Module:
    # DFlash: derive cross-checkpoint config before the draft build
    # clears speculative_config.
    if (
        vllm_config.speculative_config is not None
        and vllm_config.speculative_config.method == "dflash"
    ):
        _derive_dflash_config(vllm_config)

    original_speculative_config = vllm_config.speculative_config
    # Draft model must compile with max_decode_tokens=1. Clear speculative_config
    # so QaicCausalLM doesn't inherit num_spec_tokens from the target config.
    if speculative_model_type == "draft":
        from copy import copy

        vllm_config = copy(vllm_config)
        vllm_config.speculative_config = None
        # Draft model has its own KV cache on separate devices and must NOT
        # participate in KV transfer between prefill/decode servers.
        vllm_config.kv_transfer_config = None

    # Create a model instance
    if vllm_config.model_config.is_multimodal_model:
        from vllm_qaic.model_loader.qaic_multimodal import QaicMultiModal

        cls = QaicMultiModal
    else:
        cls = QaicCausalLM
    model = cls(vllm_config)

    if speculative_model_type is None:
        speculative_model_type = "default"
        model.sampler.include_gpu_probs_tensor = False
    else:
        speculative_model_type = speculative_model_type.lower()
        model.sampler.include_gpu_probs_tensor = True

    if speculative_model_type not in QAIC_DEVICE_CONFIG:
        raise ValueError(
            "Unable to find default profile for model type "
            f"{speculative_model_type}!!\n"
        )

    qaic_compile_config = _get_qaic_compile_config(
        vllm_config,
        speculative_model_type,
        speculative_config=original_speculative_config,
    )
    qpc_path: str | None = qaic_compile_config.qpc_path

    # set lora max adapters
    if vllm_config.lora_config:
        qaic_max_adapters = int(os.environ.get("VLLM_QAIC_LORA_MAX_ID_SUPPORTED", 128))

    if (
        vllm_config.model_config.runner_type == "pooling"
        and not vllm_config.model_config.is_multimodal_model
    ):
        override_qaic_config = (vllm_config.additional_config or {}).get(
            "override_qaic_config"
        ) or {}
        assert override_qaic_config.get("pooling_device"), (
            "pooling_device must be provided in override_qaic_config for pooling task"
        )
        if override_qaic_config.get(
            "pooling_device", None
        ) == "qaic" and override_qaic_config.get("task") not in ("score", "classify"):
            assert override_qaic_config.get("pooling_method"), (
                "pooling_method must be provided in override_qaic_config"
                " for qaic pooling task"
            )

    # if provided qpc is valid
    if qpc_path and not check_qpc_exists(qpc_path):
        raise ValueError(
            f"Environment variable VLLM_QAIC_QPC_PATH is set!\n"
            f"QAIC qpc path {qpc_path} doesn't exist or didn't have compiled binary!\n"
            "Unset VLLM_QAIC_QPC_PATH, if you don't want to provide compiled qpc.\n"
        )

    # set adaptername_to_id from previous dump file if qpc_path exist
    adaptername_to_id = {}
    if vllm_config.lora_config and (qpc_path and check_qpc_exists(qpc_path)):
        # check if json file exist
        if os.path.exists(f"{qpc_path}/adaptername_to_id.json"):
            with open(f"{qpc_path}/adaptername_to_id.json") as file:
                adaptername_to_id = json.load(file)
        else:
            raise FileNotFoundError(
                f"The file at {qpc_path}/adaptername_to_id.json was not found. "
                "Please provide a correct VLLM_QAIC_QPC_PATH."
            )

        # check if json file content is correct
        _lora_modules: list[LoRAModulePath] | None = (
            vllm_config.additional_config or {}
        ).get("lora_modules")
        if _lora_modules is None or not verify_adaptername_to_id_consistency(
            adaptername_to_id, _lora_modules
        ):
            raise ValueError(
                f"Inconsistent file content in {qpc_path}/adaptername_to_id.json"
                " and input lora modules."
            )

    # Generate qpc using QEfficient transformer
    if not qpc_path:
        # TODO: what will break by me doing this?
        # `_parse_quant_hf_config` no longer exists
        # quant_cfg = vllm_config.model_config._parse_quant_hf_config()
        quant_cfg = None
        quant_method = None
        if quant_cfg is not None:
            quant_method = quant_cfg.get("quant_method", "").lower()

        if (
            vllm_config.model_config.quantization is not None
            and vllm_config.model_config.quantization in ["awq", "gptq"]
            and quant_method != vllm_config.model_config.quantization
        ):
            raise ValueError(
                "Currently qaic backend only supports pre-quantized AWQ | GPTQ models"
                " via vllm!"
            )

        try:
            qeff_model = get_hf_model(
                vllm_config.model_config,
                qaic_compile_config.qaic_config,
                vllm_config.lora_config,
                qaic_compile_config.kv_offload,
                vllm_config.additional_config,
            )

            from QEfficient import (
                QEFFAutoModel,
                QEFFAutoModelForCTC,
                QEFFAutoModelForSequenceClassification,
                QEFFAutoModelForSpeechSeq2Seq,
            )
            from QEfficient.transformers.models.modeling_auto import (
                _QEFFAutoModelForImageTextToTextSingleQPC,
            )

            if isinstance(
                qeff_model,
                (
                    QEFFAutoModel,
                    QEFFAutoModelForCTC,
                    QEFFAutoModelForSequenceClassification,
                    QEFFAutoModelForSpeechSeq2Seq,
                    _QEFFAutoModelForImageTextToTextSingleQPC,
                ),
            ):
                # These model types do not expose `prefill_only` as an explicit
                # `compile()` parameter. QEFFAutoModelForCausalLM and the dual-QPC
                # image-text-to-text model (_QEffAutoModelForImageTextToTextDualQPC)
                # do support it, so they are intentionally excluded here.
                # NOTE: QEFFAutoModelForImageTextToText is a factory (__new__) that
                # returns one of the private single/dual QPC classes, so an
                # `isinstance` check against it never matches a real instance.
                # For the single-QPC path, `prefill_only` would otherwise be
                # forwarded via **compiler_options to the QAIC compiler as an
                # unknown flag — pop it to avoid unexpected behavior.
                qaic_compile_config.cfg.pop("prefill_only", None)

            if vllm_config.lora_config:
                qaic_max_adapters = int(
                    os.environ.get("VLLM_QAIC_LORA_MAX_ID_SUPPORTED", 128)
                )
                logger.info(
                    "Transforming and compiling lora model using QEfficient library"
                )

                # search adapter in cache
                _lora_modules = (vllm_config.additional_config or {}).get(
                    "lora_modules"
                )
                if not _lora_modules:
                    # search adapter in cache
                    filtered_cached_lora_module_paths = search_adapters_in_cache(
                        vllm_config.model_config.model
                    )

                    # error out if cache is empty
                    if len(filtered_cached_lora_module_paths) == 0:
                        raise ValueError(
                            "No adapter in cache, please either download some "
                            "into HF_HOME or provide lora_modules list."
                        )
                    # set lora_modules
                    _lora_modules = filtered_cached_lora_module_paths
                    vllm_config.additional_config["lora_modules"] = _lora_modules

                # error out if reach adapter limit
                assert len(_lora_modules) <= qaic_max_adapters, (
                    f"Number of cached adapters exceed limitation of "
                    f"{qaic_max_adapters}. Please either delete adapters from "
                    "HF_HOME or specify adapters in lora_modules."
                )

                # load adapters to model
                for lora_module_path in _lora_modules:
                    model_dir = lora_module_path.path.split("/")[-3]
                    adapter_model_id = (
                        f"{model_dir.split('--')[1]}/{model_dir.split('--')[2]}"
                    )
                    qeff_model.load_adapter(
                        adapter_model_id,
                        lora_module_path.name,
                    )  # adapters with inconsistent target_modules or ranks
                    # will not be added here (TODO: add another check here)

                # get adaptername_to_id
                adaptername_to_id = qeff_model.active_adapter_to_id

            else:
                logger.info(
                    "Transforming and compiling model[%s] using QEfficient library",
                    speculative_model_type,
                )
            logger.info("QEFF Compile called with %s", qaic_compile_config.cfg)
            qpc_path = qeff_model.compile(**qaic_compile_config.cfg)
            if isinstance(qpc_path, dict):
                if (
                    "skip_lang" in qaic_compile_config.cfg
                    and qaic_compile_config.cfg["skip_lang"]
                ):
                    _qpc = qpc_path.get("vision_qpc_path")
                elif (
                    "prefill_only" in qaic_compile_config.cfg
                    and qaic_compile_config.cfg["prefill_only"]
                ):
                    _qpc = qpc_path.get("lang_prefill_qpc_path")
                elif (
                    "prefill_seq_len" in qaic_compile_config.cfg
                    and qaic_compile_config.cfg["prefill_seq_len"] == 1
                ):
                    _qpc = qpc_path.get("lang_decode_qpc_path")
                else:
                    _qpc = qpc_path.get("lang_qpc_path")
                if _qpc is None:
                    raise ValueError(
                        "Failed to extract QPC path from compilation result dictionary"
                    )
                qpc_path = _qpc
        except Exception as e:
            logger.error("Failed to transform and compile the model! %s", e)
            raise e

    # dump adaptername_to_id to folder for the first compilation
    if vllm_config.lora_config and not os.path.exists(
        f"{qpc_path}/adaptername_to_id.json"
    ):
        with open(f"{qpc_path}/adaptername_to_id.json", "w") as file:
            json.dump(adaptername_to_id, file)
            logger.info(
                "Dump adaptername_to_id mapping to %s/adaptername_to_id.json",
                qpc_path,
            )

    if speculative_model_type != "default":
        logger.info(
            "Spec model type %s_%s",
            speculative_model_type,
            qaic_compile_config.num_logits_to_keep,
        )

    logger.info("Using qpc:-%s", qpc_path)

    if qaic_compile_config.compile_only:
        if raise_on_compile_complete:
            # Hack for Model-IP execution flow
            # TODO: remove this in future
            # This will create error in parent process if exited,
            # need better solution in future
            raise QaicCompilationComplete()
        # A target with a draft model must return so the drafter can compile.
        # Set safe defaults because model.load_model() does not run here.
        model.disagg_serving_en = False
        return model.eval()

    if qaic_compile_config.include_sampler is not None:
        model.include_sampler = bool(qaic_compile_config.include_sampler)
        model.return_pdfs = bool(
            model.include_sampler and qaic_compile_config.return_pdfs
        )
        if qaic_compile_config.max_top_k_ids is not None:
            model.max_top_k_ids = min(
                int(qaic_compile_config.max_top_k_ids),
                model.vocab_size,
            )
    # Load the weights from the cached or downloaded files.
    # model_config.qpc in None
    model.load_model(
        qpc_path=qpc_path,
        device_id=qaic_compile_config.device_group,
        num_logits_to_keep=qaic_compile_config.num_logits_to_keep,
        stages=qaic_compile_config.stages,
        kv_transfer_role=(
            vllm_config.kv_transfer_config.kv_role
            if vllm_config.kv_transfer_config
            else None
        ),
    )

    return model.eval()


# -----------------------------------------------------------------------
# old `qaic.py` imports
# -----------------------------------------------------------------------

VLLM_CACHE_DTYPE_TO_QAIC_CACHE_DTYPE = {
    "auto": "fp16",
    "fp8": "mxint8",
    "mxint8": "mxint8",
}

single_qpc_config = {
    "qpc_path": os.environ.get("VLLM_QAIC_QPC_PATH", None),
    "mos": os.environ.get("VLLM_QAIC_MOS", None),
    "aic_enable_depth_first": os.environ.get("VLLM_QAIC_DFS_EN", None),
    "device_group": os.environ.get(current_platform.device_control_env_var, None),
    "num_cores": os.environ.get("VLLM_QAIC_NUM_CORES", None),
    "compiler_args": os.environ.get("VLLM_QAIC_COMPILER_ARGS", None),
}

QAIC_DEVICE_CONFIG = {
    "target": {
        "qpc_path": os.environ.get("VLLM_QAIC_SPEC_TARGET_QPC_PATH", None),
        "mos": os.environ.get("VLLM_QAIC_SPEC_TARGET_MOS", None),
        "aic_enable_depth_first": os.environ.get("VLLM_QAIC_SPEC_TARGET_DFS_EN", None),
        "device_group": os.environ.get("VLLM_QAIC_SPEC_TARGET_QID", None),
        "num_cores": os.environ.get("VLLM_QAIC_SPEC_TARGET_NUM_CORES", None),
        "compiler_args": os.environ.get("VLLM_QAIC_SPEC_TARGET_COMPILER_ARGS", None),
    },
    "draft": {
        "qpc_path": os.environ.get("VLLM_QAIC_SPEC_DRAFT_QPC_PATH", None),
        "mos": os.environ.get("VLLM_QAIC_SPEC_DRAFT_MOS", None),
        "aic_enable_depth_first": os.environ.get("VLLM_QAIC_SPEC_DRAFT_DFS_EN", None),
        "mxint8_kv_cache": os.environ.get("VLLM_QAIC_SPEC_DRAFT_KV_COMPRESSION", None),
        "device_group": os.environ.get("VLLM_QAIC_SPEC_DRAFT_QID", None),
        "num_cores": os.environ.get("VLLM_QAIC_SPEC_DRAFT_NUM_CORES", None),
        "compiler_args": os.environ.get("VLLM_QAIC_SPEC_DRAFT_COMPILER_ARGS", None),
    },
    "default": single_qpc_config,
    "turbo": single_qpc_config,
}


@dataclass
class QaicCompileConfig:
    compile_only: bool
    qpc_path: str
    device_group: list[int]
    cfg: dict[str, Any]
    num_logits_to_keep: int | None
    kv_offload: bool
    include_sampler: bool | None
    include_guided_decoding: bool | None
    return_pdfs: bool | None
    max_top_k_ids: int | None
    qaic_config: dict[str, Any] | None = None
    stages: int | None = 1


# -----------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------


def check_qpc_exists(qpc_path: str) -> bool:
    bin_path = os.path.join(qpc_path, "programqpc.bin")
    if not os.path.exists(qpc_path):
        return False
    if not os.path.isdir(qpc_path) and "programqpc.bin" in qpc_path:
        return True
    return os.path.exists(bin_path)


def is_json_serializable(obj):
    try:
        json.dumps(obj)
        return True
    except Exception:
        return False


def get_hf_model(
    model_config: ModelConfig,
    qaic_config: dict | None = None,
    lora_config=None,
    kv_offload=False,
    additional_config: dict | None = None,
):
    logger.info("Downloading model from Hugging face server")
    from QEfficient import (
        QEFFAutoModel,
        QEFFAutoModelForCausalLM,
        QEFFAutoModelForImageTextToText,
        QEFFAutoModelForSequenceClassification,
        QEFFAutoModelForSpeechSeq2Seq,
    )
    from QEfficient.peft.lora import QEffAutoLoraModelForCausalLM

    QEff_class_mapping = {
        "default": QEFFAutoModelForCausalLM,
        "lora": QEffAutoLoraModelForCausalLM,
        "imagetext": QEFFAutoModelForImageTextToText,
        "speech": QEFFAutoModelForSpeechSeq2Seq,
        "encode": QEFFAutoModel,
        "seq_classify": QEFFAutoModelForSequenceClassification,
    }
    hf_config = model_config.hf_config
    # DFlash DLM: unwrap vLLM's EAGLEConfig wrapper so QEfficient sees the
    # native checkpoint config.
    _eagle_inner = getattr(hf_config, "model", None)
    if (
        hf_config.model_type == "eagle"
        and isinstance(_eagle_inner, PretrainedConfig)
        and getattr(_eagle_inner, "model_type", None) != "eagle"
    ):
        # Keep architectures so QEfficient dispatches on DFlashDraftModel.
        if getattr(hf_config, "architectures", None):
            _eagle_inner.architectures = hf_config.architectures
        hf_config = _eagle_inner
    if hf_config.model_type in _CONFIG_REGISTRY or not is_json_serializable(hf_config):
        # If vllm uses a custom model config class,
        # convert it back to the transformers config class
        import transformers
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

        config_cls = transformers.AutoConfig
        # AutoConfig may have been overridden by vLLM's compatibility registry.
        if hf_config.model_type in _CONFIG_REGISTRY:
            config_name = CONFIG_MAPPING_NAMES.get(hf_config.model_type)
            if config_name is not None:
                config_cls = getattr(transformers, config_name)
        pretrained_hf_config = config_cls.from_pretrained(
            model_config.model,
            trust_remote_code=model_config.trust_remote_code,
        )
        hf_config = config_cls.from_pretrained(
            model_config.model,
            trust_remote_code=model_config.trust_remote_code,
            **hf_config.to_dict(),
        )
        # If tie_word_embeddings is not set correctly,
        # single QPC's output would be wrong
        hf_config.tie_word_embeddings = pretrained_hf_config.tie_word_embeddings
    # For Gptoss models, vllm sets the quantization to gpt_oss_mxfp4 while qeff
    # needs mxfp4 quantization. Because of this mismatch, qeff do not adds MoE
    # weights to the graph and model generates garbage output
    # Internally too qefficient doesn't support mxfp4, they will accept this
    # flag and internally dequantize the model weights to fp16/fp32
    architectures = getattr(hf_config, "architectures", None) or []
    quantization_config = getattr(hf_config, "quantization_config", None)
    if "GptOssForCausalLM" in architectures:
        if isinstance(quantization_config, dict):
            if quantization_config.get("quant_method") == "gpt_oss_mxfp4":
                quantization_config["quant_method"] = "mxfp4"
        elif (
            quantization_config is not None
            and getattr(quantization_config, "quant_method", None) == "gpt_oss_mxfp4"
        ):
            quantization_config.quant_method = "mxfp4"
    override_qaic_config = (
        additional_config.get("override_qaic_config") if additional_config else None
    )
    args = {
        "continuous_batching": (override_qaic_config or {}).get(
            "continuous_batching", True
        ),
        "weight_free": (override_qaic_config or {}).get("weight_free", False),
        "qaic_config": qaic_config,
        "trust_remote_code": model_config.trust_remote_code,
        "revision": model_config.revision,
        "code_revision": model_config.code_revision,
        "attn_implementation": "eager",
        "config": hf_config,
        "kv_offload": kv_offload,
    }
    if override_qaic_config and override_qaic_config.get("pretrained_extra_args", None):
        pretrained_extra_args = override_qaic_config["pretrained_extra_args"]
        args.update(pretrained_extra_args)
        override_qaic_config.pop("pretrained_extra_args")

    # Match QEfficient's native-BF16 inference path explicitly, but only on
    # AI200: the AOT compiler rejects BF16 HMX ops on AI100. Otherwise — and
    # when the part cannot be determined — leave torch_dtype as supplied by
    # pretrained_extra_args.
    if (
        model_config.dtype == torch.bfloat16
        and current_platform.get_hw_version(
            current_platform.get_hw_query_device_id(additional_config)
        )
        == AIC_HW_VERSION_AI200
    ):
        args["torch_dtype"] = torch.bfloat16

    model_type = "lora" if lora_config else "default"
    if model_config.is_multimodal_model:
        if model_config.hf_config.model_type == "whisper":
            model_type = "speech"
            del args["kv_offload"]
        elif model_config.hf_config.model_type != "internvl_chat":
            # InternVL uses QEFFAutoModelForCausalLM (the default class)
            model_type = "imagetext"
        # On-device sampling is supported with multimodality
        # Continuous batching is supported for dual QPC VLMs
        # Continuous batching is not supported for audio models
        if not kv_offload or model_type == "speech":
            del args["continuous_batching"]
        if model_type == "speech":
            del args["qaic_config"]
    if model_config.runner_type == "pooling" and not model_config.is_multimodal_model:
        _task = (override_qaic_config or {}).get("task", None)
        model_type = "seq_classify" if _task in ("score", "classify") else "encode"
        del args["continuous_batching"]
        del args["qaic_config"]
        del args["kv_offload"]
        # pooling_method is only needed for task="embed" (sequence-level
        # reduction: mean/cls/etc.). classify/token_embed/token_classify/
        # embed&token_classify tasks don't require a pooling_method.
        if override_qaic_config and (
            "pooling_device" in override_qaic_config
            and override_qaic_config["pooling_device"] == "qaic"
            and _task not in ("score", "classify")
        ):
            args["pooling"] = override_qaic_config["pooling_method"]
    if args["weight_free"] and model_type not in ("default", "encode", "imagetext"):
        raise ValueError(
            "weight_free=True is only supported for causal LM, embedding, "
            "and image-text-to-text models on the QAIC backend "
            "(QEFFAutoModelForCausalLM / QEffAutoModel / "
            f"QEFFAutoModelForImageTextToText); not supported for "
            f"model_type={model_type!r} (LoRA, speech, and "
            "sequence-classification models)."
        )
    max_retries = 8
    retry_count = 0
    import requests

    logger.info(
        "QEFF Pretrained called with %s",
        {k: v for k, v in args.items() if k != "config"},
    )
    while retry_count < max_retries:
        try:
            model_hf = QEff_class_mapping[model_type].from_pretrained(
                model_config.model, **args
            )
            break
        except requests.ReadTimeout as e:
            logger.info("HF hub read timeout: %s", e)
            retry_count += 1
        except requests.exceptions.HTTPError as e:
            retry_count = max_retries
            if e.response.status_code == 401:
                logger.error(
                    "You need to set HF_TOKEN environment"
                    " variable to download private"
                    " checkpoints."
                )
            else:
                raise e
        except Exception as e:
            logger.warning("Unable to access HF hub due to an exception: %s", e)
            retry_count += 1
    if retry_count >= max_retries:
        raise ValueError(
            f"Unable to download model {model_config.model} from Hugging face!"
        )
    return model_hf


def search_adapters_in_cache(base_model_name: str) -> list[LoRAModulePath]:
    cached_lora_module_paths = []
    hf_home = os.environ.get("HF_HOME", None)
    hf_dir = f"{hf_home}/hub"
    if not any(os.scandir(hf_home)) or not any(os.scandir(hf_dir)):
        return []
    hf_root, hf_dirs, hf_files = next(os.walk(hf_dir))
    for model_dir in [
        m for m in hf_dirs if m.startswith("models")
    ]:  # walk through all models or adapter subdirs
        root, dirs, files = next(os.walk(f"{hf_root}/{model_dir}/snapshots"))
        if len(dirs) and os.path.isfile(f"{root}/{dirs[0]}/adapter_config.json"):
            cached_lora_module_paths.append(
                LoRAModulePath(
                    name=f"{model_dir.split('--')[2]}", path=f"{root}/{dirs[0]}"
                )
            )
    # filter out adapters that are with different base models
    filtered_cached_lora_module_paths = []
    for lora_module_path in cached_lora_module_paths:
        if (
            PeftConfig.from_pretrained(lora_module_path.path).base_model_name_or_path
            == base_model_name
        ):
            filtered_cached_lora_module_paths.append(lora_module_path)
    return filtered_cached_lora_module_paths


def verify_adaptername_to_id_consistency(
    json_file_input: dict, lora_modules_input: list[LoRAModulePath]
) -> bool:
    for i in range(len(lora_modules_input)):
        if (lora_modules_input[i].name not in json_file_input) or (
            json_file_input[lora_modules_input[i].name] != i + 1
        ):
            return False
    return True


def _get_qaic_compile_config(
    vllm_config: VllmConfig,
    speculative_model_type: str = "default",
    speculative_config: Any | None = None,
) -> QaicCompileConfig:
    mxfp6_en, mxint8_en = False, False
    # mxfp6
    if (
        isinstance(vllm_config.model_config.quantization, str)
        and vllm_config.model_config.quantization == "mxfp6"
    ):
        mxfp6_en = True
    # mxint8
    if (
        "mxint8"
        in VLLM_CACHE_DTYPE_TO_QAIC_CACHE_DTYPE[vllm_config.cache_config.cache_dtype]
    ):
        mxint8_en = True
    # Number of kv cache blocks should be same as num_gpu_blocks, if CPL==blk_size
    kv_cache_batch_size = vllm_config.cache_config.num_cpu_blocks
    additional_config = vllm_config.additional_config or {}
    dflash_cfg = additional_config.get("dflash_cfg")
    is_dflash_vlm = (
        dflash_cfg is not None
        and dflash_cfg.get("tlm_model_type") in DFLASH_VLM_MODEL_TYPES
    )
    is_kv_consumer = bool(
        vllm_config.kv_transfer_config
        and vllm_config.kv_transfer_config.kv_role == "kv_consumer"
    )
    prefill_only = None
    kv_role = None
    # prefill_only options
    if vllm_config.kv_transfer_config:
        kv_role = vllm_config.kv_transfer_config.kv_role
        if kv_role == "kv_producer":
            prefill_only = True
        elif is_kv_consumer:
            prefill_only = False

    _device_group = additional_config.get("device_group")

    # update default settings with user overrides from additional_config
    override_qaic_config: dict[str, Any] | None = (
        vllm_config.additional_config or {}
    ).get("override_qaic_config")

    # Prepare default config
    cfg: dict[str, Any] = {
        "qpc_path": None,
        "prefill_seq_len": 128,
        "ctx_len": vllm_config.model_config.max_model_len,
        "batch_size": vllm_config.scheduler_config.max_num_seqs
        if is_kv_consumer
        else 1,
        "full_batch_size": vllm_config.scheduler_config.max_num_seqs,
        "kv_cache_batch_size": kv_cache_batch_size,
        "device_group": _device_group,
        "num_devices": len(_device_group) if _device_group is not None else 1,
        "num_cores": None,
        "mxfp6_matmul": mxfp6_en,
        "mxint8_kv_cache": mxint8_en,
        "num_speculative_tokens": None,
        "aic_enable_depth_first": not is_dflash_vlm,
        "mos": -1,
        "prefill_only": prefill_only,
        "compile_only": False,
    }
    cfg.update(_clean_config(override_qaic_config, vllm_config))
    # weight_free is from_pretrained()-only; strip so it doesn't leak into
    # compile()'s **compiler_options. use_onnx_subfunctions must be passed explicitly.
    cfg.pop("weight_free", None)
    # update through environment variable
    cfg.update(_clean_config(QAIC_DEVICE_CONFIG[speculative_model_type]))
    if speculative_model_type == "draft":
        # The draft model is never disaggregated: it always runs its own
        # prefill inline (see qaic_draft_model.py's propose()), so it needs
        # both Prefill and Decode specializations compiled. Undo any
        # prefill_only=False inherited from the decode instance's shared
        # override_qaic_config, which is only correct for the disaggregated
        # target (whose prefill runs on a separate prefill server).
        cfg["prefill_only"] = prefill_only
    # set aic num core as per the hw if not provided
    if cfg["num_cores"] is None:
        _hw_num_cores = 16
        try:
            from qaicrt import Util as qaic_util
        except ImportError:
            import platform
            import sys

            sys.path.append(f"/opt/qti-aic/dev/lib/{platform.machine()}")
            from qaicrt import Util as qaic_util
        from qaicrt import QStatus

        if cfg["device_group"] is not None:
            for id in cfg["device_group"]:
                _nsp_info = qaic_util().getResourceInfo(id)
                if _nsp_info[0] != QStatus.QS_SUCCESS:
                    raise ValueError(f"device_id {id} is not available !!")
                _hw_num_cores = min(_hw_num_cores, _nsp_info[1].nspTotal)
        cfg["num_cores"] = _hw_num_cores
        # Applicable for draft-target spd scheme
        effective_speculative_config = (
            speculative_config
            if speculative_config is not None
            else vllm_config.speculative_config
        )
        if effective_speculative_config and "draft" in (
            effective_speculative_config.method
        ):
            other_cfg: dict[str, Any] = {"device_group": cfg["device_group"]}
            draft_override: dict[str, Any] | None = (
                vllm_config.additional_config or {}
            ).get("draft_override_qaic_config")
            if speculative_model_type == "target" and draft_override is not None:
                other_cfg.update(_clean_config(draft_override, vllm_config))
                other_cfg.update(
                    _clean_config(
                        {
                            "device_group": os.environ.get(
                                "VLLM_QAIC_SPEC_DRAFT_QID", None
                            )
                        }
                    )
                )
            else:
                # update default settings
                _override: dict[str, Any] | None = (
                    vllm_config.additional_config or {}
                ).get("override_qaic_config")
                other_cfg.update(_clean_config(_override, vllm_config))
                other_cfg.update(
                    _clean_config(
                        {
                            "device_group": os.environ.get(
                                "VLLM_QAIC_SPEC_TARGET_QID", None
                            )
                        }
                    )
                )
            if other_cfg["device_group"] == cfg["device_group"]:
                _targetCoreCount = cdiv(_hw_num_cores, 2)
                if speculative_model_type == "target":
                    cfg["num_cores"] = _targetCoreCount
                else:
                    cfg["num_cores"] = _hw_num_cores - _targetCoreCount
    if not vllm_config.cache_config.enable_prefix_caching:
        del cfg["kv_cache_batch_size"]
    if cfg["mos"] == -1:
        del cfg["mos"]
    num_logits_to_keep = None
    # DFlash DLM build: prefill-only with prefill_seq_len == block_size.
    if speculative_model_type == "draft" and dflash_cfg is not None:
        block_size = int(dflash_cfg["block_size"])
        cfg["prefill_only"] = True
        cfg["prefill_seq_len"] = block_size
        cfg["dflash_block_size"] = block_size
        cfg.pop("num_speculative_tokens", None)
    elif speculative_model_type in ("target", "turbo"):
        spec_cfg = vllm_config.speculative_config
        K = spec_cfg.num_speculative_tokens if spec_cfg else None
        # For ngram/suffix, compile two decode specializations: K=0 (fallback,
        # no proposals) and K=max (full SpD).  The K=0 kernel is used on steps
        # where the proposer finds no matches, avoiding the wasted 5-token
        # forward pass.  For draft_model the single K is sufficient.
        uses_variable_k = bool(
            spec_cfg
            and (
                spec_cfg.method in ("ngram", "suffix")
                or (spec_cfg.method == "draft_model" and is_kv_consumer)
            )
        )
        if spec_cfg and spec_cfg.method == "dflash" and K:
            # DFlash public K is block_size - 1 (bonus token in slot 0), so the
            # DLM block_size is K + 1; keep all block_size logits.
            cfg["num_speculative_tokens"] = K
            cfg["dflash_block_size"] = K + 1
            num_logits_to_keep = K + 1
        elif uses_variable_k and K:
            cfg["num_speculative_tokens"] = [0, K]
            num_logits_to_keep = K + 1
        else:
            cfg["num_speculative_tokens"] = K
            num_logits_to_keep = K + 1 if K is not None else None
    else:
        del cfg["num_speculative_tokens"]
    qpc_idx = None
    kv_offload = False
    if vllm_config.model_config.is_multimodal_model:
        hf_config = vllm_config.model_config.hf_config
        if vis_cfg := getattr(hf_config, "vision_config", None):
            kv_offload = cfg.pop("kv_offload", True)
            if "height" not in cfg:
                cfg["img_size"] = getattr(vis_cfg, "image_size", 448)
            mm_kwargs = (
                vllm_config.model_config.multimodal_config.mm_processor_kwargs or {}
            )
            if max_dynamic_patch := getattr(hf_config, "max_dynamic_patch", None):
                # For InternVL
                use_thumbnail = getattr(hf_config, "use_thumbnail", False)
                cfg["num_patches"] = mm_kwargs.get(
                    "max_dynamic_patch", max_dynamic_patch
                ) + int(mm_kwargs.get("use_thumbnail", use_thumbnail))
            if max_patches := mm_kwargs.get("max_patches"):
                # For Llama4
                cfg["max_num_tiles"] = max_patches + 1
        else:
            # Audio models (e.g. Whisper):
            # QEff requires fixed prefill_seq_len=1, no batching.
            if "encoder_ctx_len" not in cfg:
                cfg["encoder_ctx_len"] = getattr(
                    hf_config, "max_source_positions", None
                )
            cfg["prefill_seq_len"] = 1

        if kv_offload:
            # Dual QPC approach: select which QPC to load based on which
            # path is skipped.
            skip_lang = cfg.get("skip_lang", False)
            skip_vision = cfg.get("skip_vision", False)
            if not skip_lang and not skip_vision:
                # Default: skip lang for pooling (embedding), skip vision otherwise.
                skip_lang = vllm_config.model_config.runner_type == "pooling"
                skip_vision = not skip_lang
                cfg["skip_lang" if skip_lang else "skip_vision"] = True
            qpc_idx = 0 if skip_lang else 1
            if not skip_lang:
                cfg["vision_size"] = cfg["prefill_seq_len"]
        else:
            assert cfg["full_batch_size"] == 1, (
                "Multimodal models do not support batching yet. "
                "Please set `max_num_seqs` (decode batch size) to 1."
            )
            del cfg["full_batch_size"]
    # QEfficient consumes qaic_config at both model construction and compile
    # time. Keep a private copy so adding QAIC defaults below does not mutate
    # the caller's override, then restore the finalized value to cfg before
    # qeff_model.compile(**cfg).
    configured_qaic_config = (override_qaic_config or {}).get("qaic_config")
    qaic_config: dict[str, Any] | None = (
        deepcopy(configured_qaic_config) if configured_qaic_config is not None else None
    )
    for key in ("replicate_kv_heads", "num_replicate_kv_heads"):
        if override_qaic_config and key in override_qaic_config:
            if qaic_config is None:
                qaic_config = {}
            qaic_config.setdefault(key, override_qaic_config.pop(key))
            cfg.pop(key, None)
    if qaic_config is None:
        qaic_config = dict()
    context_kv = bool(qaic_config.pop("dflash_context_kv", False))
    if context_kv:
        if dflash_cfg is None or not vllm_config.kv_transfer_config:
            raise ValueError(
                "DFlash context-KV is only supported in disaggregated serving."
            )
        if vllm_config.model_config.hf_config.model_type not in {
            "qwen3",
            "llama",
            "qwen3_5",
            "qwen3_5_moe",
        }:
            raise ValueError("Unsupported target architecture for DFlash context-KV.")
    if speculative_model_type in ("target", "turbo"):
        qaic_config["speculative_model_type"] = speculative_model_type
    # DFlash cross-checkpoint injection for QEfficient DFlash transforms.
    if dflash_cfg is not None:
        if speculative_model_type == "draft":
            qaic_config["dflash_dlm"] = True
            qaic_config["dflash_tlm_repo"] = dflash_cfg["tlm_repo"]
            if dflash_cfg.get("is_dflash2"):
                # Phase one uses the existing argmax proposer, without top-k rescoring.
                qaic_config["dflash_emit_selector_hidden"] = False
                cfg["node_precision_info"] = True
                cfg["use_onnx_subfunctions"] = False
            if is_dflash_vlm:
                # DFlashDLMTransform copies TLM embeddings into the draft; VLM
                # checkpoints use this key instead of model.embed_tokens.weight.
                qaic_config["dflash_tlm_embedding_key"] = (
                    "model.language_model.embed_tokens.weight"
                )
        elif speculative_model_type in ("target", "turbo"):
            qaic_config["target_layer_ids"] = dflash_cfg["target_layer_ids"]
            qaic_config["dflash_dlm_repo"] = dflash_cfg["dlm_repo"]
            if dflash_cfg.get("is_dflash2"):
                qaic_config["dflash2_checkpoint"] = dflash_cfg["dlm_repo"]
                qaic_config["dflash_block_size"] = dflash_cfg["block_size"]
            model_type = vllm_config.model_config.hf_config.model_type
            if is_dflash_vlm:
                # Export Gemma4 decoder blocks as subfunctions
                # to avoid the slow flattened path with generated FP32 overrides.
                cfg["use_onnx_subfunctions"] = model_type == "gemma4"
                if not vllm_config.kv_transfer_config:
                    cfg["split_model_io"] = True
                cfg.pop("num_speculative_tokens", None)
                # Image features remain resident while language chunks advance.
                cfg.pop("vision_size", None)
            if model_type == "gemma4":
                # Use FP32 for Gemma4 nodes that can overflow in FP16.
                # QEfficient excludes MatMul from these precision overrides.
                cfg["node_precision_info"] = True
            if model_type in {"qwen3_5", "qwen3_5_moe"}:
                block_size = dflash_cfg["block_size"]
                if block_size < 2 or block_size & (block_size - 1):
                    raise ValueError(
                        "Qwen3.5 DFlash requires power-of-two block_size >= 2."
                    )
                if (
                    cfg["prefill_seq_len"] < 2 * block_size
                    or cfg["prefill_seq_len"] % block_size
                ):
                    raise ValueError(
                        "Qwen3.5 DFlash prefill_seq_len must be divisible by "
                        "block_size and >= 2 * block_size."
                    )
                # Qwen3.5 verification uses the multi-token prefill graph;
                # prefill_only selects that graph, not a disaggregated role.
                cfg["prefill_only"] = True
                if model_type == "qwen3_5_moe":
                    cfg["enable_chunking"] = True
            if vllm_config.kv_transfer_config:
                if is_dflash_vlm:
                    if not is_kv_consumer and int(cfg.get("stages", 1)) > 1:
                        cfg["split_model_io"] = True
                        cfg.pop("split_retained_state_io", None)
                    else:
                        cfg["split_retained_state_io"] = True
                        cfg.pop("split_model_io", None)
                if not is_kv_consumer:
                    if context_kv:
                        qaic_config["dflash_context_kv"] = True
                    num_logits_to_keep = 1
    # On Device Sampling
    if cfg.get("aic_include_sampler") is not None:
        qaic_config["include_sampler"] = cfg["aic_include_sampler"]
        if cfg.get("aic_return_pdfs") is not None:
            qaic_config["return_pdfs"] = cfg["aic_return_pdfs"]
            del cfg["aic_return_pdfs"]
        if cfg.get("max_top_k_ids") is not None:
            qaic_config["max_top_k_ids"] = min(
                int(cfg["max_top_k_ids"]),
                vllm_config.model_config.get_vocab_size(),
            )
            del cfg["max_top_k_ids"]
        if cfg.get("aic_include_guided_decoding") is not None:
            qaic_config["include_guided_decoding"] = cfg["aic_include_guided_decoding"]
            del cfg["aic_include_guided_decoding"]
        del cfg["aic_include_sampler"]
    include_sampler: bool | None = None
    return_pdfs: bool | None = None
    max_top_k_ids: int | None = None
    include_guided_decoding: bool | None = None
    if qaic_config is not None:
        include_sampler = qaic_config.get("include_sampler")
        if include_sampler is not None:
            return_pdfs = qaic_config.get("return_pdfs")
            max_top_k_ids = qaic_config.get("max_top_k_ids", 512)
            include_guided_decoding = qaic_config.get("include_guided_decoding")
    # Check CCL is enabled
    if (
        "ccl_enabled" in cfg
        or len(cfg.get("comp_ctx_lengths_prefill", [])) > 0
        or len(cfg.get("comp_ctx_lengths_decode", [])) > 0
    ):
        qaic_config["ccl_enabled"] = True
        if not cfg.pop("ccl_enabled", False):
            cfg["comp_ctx_lengths_prefill"] = (
                [vllm_config.model_config.max_model_len]
                if (len(cfg.get("comp_ctx_lengths_prefill", [])) == 0)
                else cfg.get("comp_ctx_lengths_prefill")
            )
            cfg["comp_ctx_lengths_decode"] = (
                [vllm_config.model_config.max_model_len]
                if (len(cfg.get("comp_ctx_lengths_decode", [])) == 0)
                else cfg.get("comp_ctx_lengths_decode")
            )

    if vllm_config.cache_config.enable_prefix_caching:
        logger.info(
            "Num KV Blocks: %s",
            (vllm_config.cache_config.num_gpu_blocks_override - 1)
            // vllm_config.scheduler_config.max_num_seqs,
        )
        qaic_config["num_kv_blocks"] = (
            vllm_config.cache_config.num_gpu_blocks_override - 1
        ) // vllm_config.scheduler_config.max_num_seqs
        qaic_config["blocking_mode"] = "kv_paged"
    else:
        qaic_config.setdefault("blocking_mode", "")
    qpc_path = cfg.pop("qpc_path")
    if qpc_path and kv_offload and len(qpc_path.split(":")) > 1:
        assert qpc_idx is not None
        qpc_path = qpc_path.split(":")[qpc_idx]
    stages = int(cfg.pop("stages", 1))
    # pretrained_extra_args is a from_pretrained argument handled in get_hf_model;
    # it must not be forwarded to qeff_model.compile() or qaic-compile.
    cfg.pop("pretrained_extra_args", None)
    # "mdp_num_partitions" is needed for new MDP parititoner in QEFF
    if stages != 1 and "mdp_load_partition_config" not in cfg:
        cfg["mdp_num_partitions"] = stages
    if (
        vllm_config.model_config.runner_type == "pooling"
        and not vllm_config.model_config.is_multimodal_model
    ):
        if "prefill_seq_len" in cfg:
            cfg["seq_len"] = cfg["prefill_seq_len"]
            del cfg["prefill_seq_len"]
        if "ctx_len" in cfg:
            del cfg["ctx_len"]
        if "full_batch_size" in cfg:
            cfg["batch_size"] = cfg["full_batch_size"]
            del cfg["full_batch_size"]
    if "pooling_device" in cfg:
        del cfg["pooling_device"]
    if "pooling_method" in cfg:
        del cfg["pooling_method"]
    if "normalize" in cfg:
        del cfg["normalize"]
    if "softmax" in cfg:
        del cfg["softmax"]
    if "task" in cfg:
        del cfg["task"]
    if "kv_block_size" in cfg:
        del cfg["kv_block_size"]
    from .qaic_session_np import VLLM_KV_CACHE_PREFIX

    # Config cleaning lowercases strings; transfer binding names are case-sensitive.
    draft_context_import = (
        speculative_model_type == "draft"
        and dflash_cfg is not None
        and cfg.get("kv_cache_prefix") == VLLM_KV_CACHE_PREFIX.lower()
    )
    if vllm_config.kv_transfer_config or draft_context_import:
        cfg["kv_cache_prefix"] = VLLM_KV_CACHE_PREFIX
    if qaic_config is not None:
        # qeff_model.compile(**cfg) is the production boundary that applies
        # blocking and MoE transforms. Do not drop this nested configuration.
        cfg["qaic_config"] = qaic_config
    print(cfg)
    device_group = cfg.pop("device_group")
    if "io_encrypt" in cfg:
        # Currently Model IP flow is broken into two separate runs
        # one to compile the model and another to run using qpc route
        cfg["compile_only"] = True
    compile_only = cfg.pop("compile_only", False)
    # prefill_only option
    if vllm_config.kv_transfer_config and "prefill_only" in cfg:
        assert (
            (kv_role == "kv_producer" and cfg["prefill_only"])
            or (is_kv_consumer and not cfg["prefill_only"])
            # Hybrid verification uses QEfficient's multi-token chunk graph too.
            or (
                is_kv_consumer
                and is_dflash_vlm
                and dflash_cfg["tlm_model_type"] in {"qwen3_5", "qwen3_5_moe"}
            )
            or (kv_role == "kv_both" and cfg["prefill_only"] is None)
        ), (
            "prefill_only False is only supported for kv_consumer"
            "prefill_only True is only supported for kv_producer"
            "prefill_only None is only supported for kv_both"
        )
    return QaicCompileConfig(
        compile_only=compile_only,
        qpc_path=qpc_path,
        device_group=device_group,
        cfg=cfg,
        num_logits_to_keep=num_logits_to_keep,
        kv_offload=kv_offload,
        include_sampler=include_sampler,
        include_guided_decoding=include_guided_decoding,
        return_pdfs=return_pdfs,
        max_top_k_ids=max_top_k_ids,
        qaic_config=qaic_config,
        stages=stages,
    )
