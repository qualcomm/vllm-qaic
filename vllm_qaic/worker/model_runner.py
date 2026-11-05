# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm/vllm/v1/worker/gpu_model_runner.py

from __future__ import annotations

import os
import time
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from queue import Queue
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.ec_transfer import get_ec_transfer, has_ec_transfer
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBase
from vllm.forward_context import get_forward_context, set_forward_context
from vllm_qaic.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding
from vllm.sequence import IntermediateTensors
from vllm.tasks import GenerationTask, SupportedTask
from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.utils.import_utils import PlaceholderModule
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    ECConnectorOutput,
    KVConnectorOutput,
    ModelRunnerOutput,
    SamplerOutput,
)
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.spec_decode.draft_model import DraftModelProposer
from vllm.v1.spec_decode.eagle import EagleProposer
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer
from vllm.v1.structured_output.utils import apply_grammar_bitmask
from vllm.v1.utils import record_function_or_nullcontext
from vllm.v1.worker.gpu_input_batch import InputBatch
from vllm.v1.worker.gpu_model_runner import GPUModelRunner
from vllm_qaic import envs
from vllm_qaic.utils.qaic_utils import compute_max_decode_tokens

try:
    import torch_qaic.profile as qaic_profile
    import torch_qaic.qaic as qaic
except ImportError:
    qaic = PlaceholderModule("qaic")
    qaic_profile = PlaceholderModule("qaic_profile")

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm_qaic.model_loader.qaic import QaicCausalLM
    from vllm.v1.spec_decode.qaic_draft_model import QaicDraftModelProposer

    from vllm_qaic.spec_decode.dflash_draft_model import QaicDFlashProposer

logger = init_logger(__name__)


class QaicPrefillBank:
    """A prefill side guard to make sure during
    nixl/mooncake transfer one request doesn't override the kv$ of another request"""

    def __init__(self, num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self.busy = [False] * num_blocks
        self.owner: dict[str, int] = {}

    def reserve(self, physical_block: int, req_id: str, drain) -> None:
        # current req_id already has a physical block reserved
        if (self.owner.get(req_id)) == physical_block:
            return

        while self.busy[physical_block]:
            drain()
            if not self.busy[physical_block]:
                break
            time.sleep(0.01)

        # assign a physical block to current req_id
        self.busy[physical_block] = True
        self.owner[req_id] = physical_block

    def mark_finished(self, req_ids) -> None:
        """
        Utility function to free physical blocks for all the prefill req_id for
        which kv$ has been send
        """
        for req_id in req_ids:
            physical_block = self.owner.pop(req_id)
            if physical_block is None:
                continue
            self.busy[physical_block] = False


class QaicExecuteModelState(NamedTuple):
    """Ephemeral cached state transferred between execute_model() and
    sample_tokens(), after execute_model() returns None.

    Additional field are added on top of ExecuteModelState for Qaic Async scheduling.
    """

    scheduler_output: SchedulerOutput
    logits: torch.Tensor
    spec_decode_metadata: SpecDecodeMetadata | None
    spec_decode_common_attn_metadata: QaicSpecDecodeCommonAttnMetadata | None
    hidden_states: torch.Tensor
    sample_hidden_states: torch.Tensor
    aux_hidden_states: list[torch.Tensor] | None
    ec_connector_output: ECConnectorOutput | None
    cudagraph_stats: CUDAGraphStat | None
    slot_mappings: dict[str, torch.Tensor] | list[dict[str, torch.Tensor]] | None
    hidden_states_decode: np.ndarray | None
    hidden_states_prefill: np.ndarray | None
    pending_prefill_exec_queue: Queue | None
    num_decodes_executed: (
        int | None
    )  # for kv_consumer this also include the last prompt token
    discard_request_mask_np: np.ndarray | None  # used to calculate partial prefills
    ods_next_token: dict[str, Any] | None  # used to capture next token in case of ods


class QaicAsyncPoolingModelRunnerOutput(AsyncModelRunnerOutput):
    """
    Async output wrapper for QAIC pooling / embedding models.

    Defers QAIC hardware wait, output-buffer processing, and pooling until
    get_output() is called, enabling the scheduler to prepare the next batch
    while the current inference is still in flight.

    IMPORTANT: execute_model() returns this object directly (not None) because
    the engine core's step_with_batch_queue() uses exec_future directly for
    pooling models and never calls sample_tokens().  Returning None would cause
    a RuntimeError in the engine core.

    The async pattern mirrors _run_decode:
      execute_model() → _run_encode() submits inference, returns Queue
                      → returns QaicAsyncPoolingModelRunnerOutput directly
      get_output()    → complete_all_inf(Queue) → process_encode_output_buffer()
                        → _pool() → ModelRunnerOutput
    """

    def __init__(
        self,
        model_runner: QaicModelRunnerAoT,
        pending_prefill_exec_queue: Queue | None,
        num_scheduled_tokens: int,
        num_scheduled_tokens_np: np.ndarray,
        kv_connector_output: KVConnectorOutput,
    ):
        self._model_runner = model_runner
        self._pending_prefill_exec_queue = pending_prefill_exec_queue
        self._num_scheduled_tokens = num_scheduled_tokens
        self._num_scheduled_tokens_np = num_scheduled_tokens_np
        self._kv_connector_output = kv_connector_output

        # Cached result, since get_output() may run early from
        # synchronize_input_prep(), then again (as a no-op) from the engine.
        self._output: ModelRunnerOutput | None = None

    def get_output(self) -> ModelRunnerOutput:
        if self._output is not None:
            return self._output

        self._model_runner.complete_all_inf(self._pending_prefill_exec_queue, 0)

        hidden_states = self._model_runner.model._process_encode_output(
            self._model_runner.model._encode_prefill_cum_sum,
            self._model_runner.model._encode_prompt_lens,
            self._model_runner.model._encode_output_key,
        )

        result = self._model_runner._pool(
            hidden_states,
            self._num_scheduled_tokens,
            self._num_scheduled_tokens_np,
            self._kv_connector_output,
        )

        # Clears the pending marker so the next batch can proceed.
        self._model_runner._pending_output = None
        self._output = result
        return result


class QaicAsyncGPUModelRunnerOutput(AsyncModelRunnerOutput):
    """
    Async output wrapper for QAIC. Defers hardware wait, hidden-state
    computation, sampling and bookkeeping until get_output() is called.
    """

    def __init__(
        self,
        model_runner: QaicModelRunnerAoT,
        state: QaicExecuteModelState,
        grammar_output: GrammarOutput | None,
        kv_connector_output: KVConnectorOutput,
        kv_connector_metadata=None,
        input_batch_req_ids=None,
        input_batch_req_id_to_index=None,
    ):
        self._model_runner = model_runner
        self._state = state
        self._grammar_output = grammar_output

        # For Disagg
        self._kv_connector_output = kv_connector_output
        self._kv_connector_metadata = kv_connector_metadata
        self._input_batch_req_ids = input_batch_req_ids
        self._input_batch_req_id_to_index = input_batch_req_id_to_index

        # Cached result, since get_output() may run early from
        # synchronize_input_prep(), then again (as a no-op) from the engine.
        self._output: ModelRunnerOutput | None = None

    def get_output(self) -> ModelRunnerOutput:
        if self._output is not None:
            return self._output

        state = self._state
        mr = self._model_runner

        # Disagg prefill: unblock the next batch early in sample_tokens() and
        # return a dummy sampler output since sampled tokens are not needed.
        if mr.is_async_kv_producer:
            # 1. Wait for inference completion
            mr.complete_all_inf(
                state.pending_prefill_exec_queue, state.num_decodes_executed
            )
            # 2. Create dummy sampler output
            sampler_output = mr._make_sampler_output(
                torch.zeros((len(self._input_batch_req_ids), 1), dtype=torch.int64)
            )
            # 3. Discard sampled tokens for partial prefills
            kv_connector_output = self._kv_connector_output
            discard_sampled_tokens_req_indices = np.nonzero(
                state.discard_request_mask_np
            )[0]
            valid_sampled_token_ids = sampler_output.sampled_token_ids.tolist()
            for i in discard_sampled_tokens_req_indices:
                valid_sampled_token_ids[int(i)].clear()
            # 4. Save KV Cache to connector
            if has_kv_transfer_group():
                kv_connector = get_kv_transfer_group()
                # Partial or full KV are handled by the connector metadata
                QaicModelRunnerAoT._save_kv_and_finalize_connector_output(
                    kv_connector,
                    kv_connector_output,
                    state.scheduler_output.finished_req_ids,
                    kv_cache_info=mr.kv_cache_info,  # type: ignore[has-type]
                    connector_metadata=self._kv_connector_metadata,
                )

                if mr.prefill_bank is not None:
                    mr._merge_pending_finished_sending(kv_connector_output)
                    mr.prefill_bank.mark_finished(
                        kv_connector_output.finished_sending or ()
                    )
            self._output = ModelRunnerOutput(
                req_ids=self._input_batch_req_ids,
                req_id_to_index=self._input_batch_req_id_to_index,
                sampled_token_ids=valid_sampled_token_ids,
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
                kv_connector_output=kv_connector_output,
                num_nans_in_logits=None,
            )
            return self._output

        # 1. Wait for inference completion
        mr.complete_all_inf(
            state.pending_prefill_exec_queue, state.num_decodes_executed
        )

        # ODS outputs the next token directly, so logits are dummy tensors used
        # only to keep the vLLM bookkeeping path intact.
        if mr.model.include_sampler:
            if self._grammar_output is not None:
                raise ValueError(
                    "Guided decoding is not supported with on-device sampling; "
                    "_grammar_output must be None"
                )
            logits = torch.zeros(mr.input_batch.num_reqs, 1)
            hidden_states = logits
            sampling_metadata = mr.input_batch.sampling_metadata
            mr.input_batch.update_async_output_token_ids()
            sampler_output = mr.model.sample(
                logits,
                sampling_metadata,
                state.ods_next_token,
            )
            mr.input_batch.prev_sampled_token_ids = None
        else:
            hidden_states, logits = mr._compute_hidden_states_and_logits(
                state.hidden_states_decode,
                state.hidden_states_prefill,
                state.num_decodes_executed,
                spec_decode_metadata=state.spec_decode_metadata,
            )
            # Apply structured output bitmasks if present.
            if self._grammar_output is not None:
                apply_grammar_bitmask(
                    state.scheduler_output, self._grammar_output, mr.input_batch, logits
                )

            sampler_output = mr._sample(logits, state.spec_decode_metadata)
            mr.input_batch.prev_sampled_token_ids = None

        # 3. Book keep to update input batch
        (
            num_nans_in_logits,
            _num_nans_device,
            logprobs_lists,
            valid_sampled_token_ids,
            prompt_logprobs_dict,
            req_ids_output_copy,
            req_id_to_index_output_copy,
            invalid_req_indices,
        ) = mr._bookkeeping_sync(
            state.scheduler_output,
            sampler_output,
            logits,
            hidden_states,
            state.scheduler_output.total_num_scheduled_tokens,
        )

        if mr.model.include_sampler:
            num_nans_in_logits = None

        # 4. Clear ephemeral state to unblock future batches
        mr.execute_model_state = None
        mr._pending_output = None

        output = ModelRunnerOutput(
            req_ids=req_ids_output_copy,
            req_id_to_index=req_id_to_index_output_copy,
            sampled_token_ids=valid_sampled_token_ids,
            logprobs=logprobs_lists,
            prompt_logprobs_dict=prompt_logprobs_dict,
            pooler_output=[],
            kv_connector_output=self._kv_connector_output,
            num_nans_in_logits=num_nans_in_logits,
        )

        sampled_token_ids = sampler_output.sampled_token_ids
        logprobs_tensors = sampler_output.logprobs_tensors
        max_gen_len = sampled_token_ids.shape[-1]

        # Release the device tensors once the copy has completed.
        if max_gen_len == 1:
            valid_sampled_token_ids = sampled_token_ids.tolist()
            for i in invalid_req_indices:
                valid_sampled_token_ids[i].clear()
            logprobs_lists = None
            if logprobs_tensors is not None:
                logprobs_lists = logprobs_tensors.tolists()
        else:
            valid_sampled_token_ids, logprobs_lists = RejectionSampler.parse_output(
                sampled_token_ids,
                mr.input_batch.vocab_size,
                invalid_req_indices,
                logprobs_tensors=logprobs_tensors,
            )

        output.sampled_token_ids = valid_sampled_token_ids
        output.logprobs = logprobs_lists

        self._output = output
        return output


@dataclass
class QaicSpecDecodeCommonAttnMetadata:
    """Minimal metadata needed for GPU-like drafter fit checks on QAIC."""

    max_seq_len: int


class QaicModelRunnerPyt(GPUModelRunner):
    """PyTorch eager-mode model runner for QAIC.

    Wraps GPUModelRunner with QAIC-specific device setup (qaic.Event /
    qaic.Stream), warm-up compilation trigger, and optional per-iteration
    profiling via torch_qaic.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        self.profiling_iter = 0
        # Finished requests not yet reported to the attention backends; steps
        # without scheduled tokens skip _prepare_inputs, so carry them over.
        self._pending_finished_req_ids: set[str] = set()
        with _torch_qaic_wrapper():
            super().__init__(vllm_config, device)

    def _init_device_properties(self) -> None:
        self.device_properties = torch.qaic.get_device_properties(self.device)
        self.num_sms = self.device_properties.multi_processor_count

    def _prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        num_scheduled_tokens: np.ndarray,
    ):
        # Propagate updated req_ids (post-reorder) to attention metadata
        # builders that support per-sequence KV caching.
        # Finished req_ids tell the attention impls which per-request KV
        # caches can be freed; a request missing from this batch (e.g. still
        # in flight in another PP micro-batch) must keep its cache.
        req_ids = list(self.input_batch.req_ids)
        finished_req_ids = self._pending_finished_req_ids
        self._pending_finished_req_ids = set()
        for kv_cache_gid_groups in self.attn_groups:
            for attn_group in kv_cache_gid_groups:
                builder = attn_group.get_metadata_builder()
                if hasattr(builder, "update_req_ids"):
                    builder.update_req_ids(req_ids, finished_req_ids)
        return super()._prepare_inputs(scheduler_output, num_scheduled_tokens)

    def _sync_device(self) -> None:
        if not isinstance(qaic, PlaceholderModule):
            qaic.synchronize()

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        self._pending_finished_req_ids |= scheduler_output.finished_req_ids
        with optional_qaic_profiling(
            profiling_dir=envs.VLLM_TORCH_QAIC_PROFILER_DIR,
            profiling_wrapper=qaic_profile.ProfileForwardWithSampling,
            model=self.model,  # type: ignore[has-type]
            n_samples=1,
            skip_first_n=0,
            device_name=str(self.device),
            profiling_iter=self.profiling_iter,
        ) as self.model:  # type: ignore[has-type]
            output = super().execute_model(
                scheduler_output=scheduler_output,
                intermediate_tensors=intermediate_tensors,
            )
        self.profiling_iter += 1
        return output


class QaicPrefillBank:
    """Guards Nixl-Pull connector from early kv$ release"""

    def __init__(self, num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self.busy = [False] * num_blocks
        self.owner: dict[str, set[int]] = {}

    def reserve(self, physical_blocks: list[int], req_id: str, drain) -> None:
        if not physical_blocks:
            return
        owned_blocks = self.owner.setdefault(req_id, set())
        for physical_block in physical_blocks:
            if physical_block in owned_blocks:
                continue
            while self.busy[physical_block]:
                drain()
                if not self.busy[physical_block]:
                    break
            self.busy[physical_block] = True
            owned_blocks.add(physical_block)

    def mark_finished(self, req_ids) -> None:
        for req_id in req_ids:
            physical_blocks = self.owner.pop(req_id, None)
            if physical_blocks is None:
                continue
            for physical_block in physical_blocks:
                self.busy[physical_block] = False


class QaicModelRunnerAoT(GPUModelRunner):
    """AoT (Ahead-of-Time) compiled model runner for QAIC.

    Runs models that have been pre-compiled for the QAIC accelerator.
    Manages separate decode / prefill execution objects, async scheduling,
    and disaggregated-serving KV transfer.
    """

    # Declared on the parent GPUModelRunner (untyped to this checker); annotate
    # so reads during __init__ do not trigger [has-type].
    use_async_scheduling: bool

    # Widen drafter type to include the QAIC-specific proposer. The parent
    # GPUModelRunner declares it without QaicDraftModelProposer; assigning
    # a QaicDraftModelProposer in load_model() would otherwise taint every
    # subsequent isinstance check and method call with [has-type] errors.
    # QaicDraftModelProposer is imported only under TYPE_CHECKING to avoid
    # a runtime circular/conditional import (it is loaded dynamically).
    drafter: (  # type: ignore[override]
        NgramProposer
        | SuffixDecodingProposer
        | EagleProposer
        | DraftModelProposer
        | QaicDraftModelProposer
        | QaicDFlashProposer
        | None
    )

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        self.profiling_iter = 0
        with _torch_cuda_wrapper():
            super().__init__(vllm_config, device)

        self.use_cuda_graph = False
        self.cascade_attn_enabled = False
        self.pin_memory = False

        assert device == torch.device("cpu")
        # --- Disaggregated serving flags (must precede drafter gating) ---
        self.is_kv_producer: bool = bool(
            vllm_config.kv_transfer_config
            and vllm_config.kv_transfer_config.kv_role == "kv_producer"
        )
        self.is_kv_consumer: bool = bool(
            vllm_config.kv_transfer_config
            and vllm_config.kv_transfer_config.kv_role == "kv_consumer"
        )
        # NIXL/Mooncake connector state; see _build_paged_torch_view_kv_caches.
        self._paged_kv_cache_buffers: list[np.ndarray] = []
        self._canon_by_idx: dict[int, torch.Tensor] = {}
        self._qpc_plane_layout: list[tuple[int, int]] = []
        self._kv_publish_pending_vids: np.ndarray | None = None
        self.kv_cache_layers: dict[str, torch.Tensor | list[torch.Tensor]] = {}
        self.prefill_bank: QaicPrefillBank | None = None
        self._pending_finished_sending: set[str] = set()
        self._kv_connector_name: str | None = (
            vllm_config.kv_transfer_config.kv_connector
            if vllm_config.kv_transfer_config
            else None
        )
        self.is_async_kv_producer: bool = self.is_kv_producer and bool(
            getattr(self, "use_async_scheduling", False)
        )
        # KV producer (prefill node) must never run the drafter; clear
        # anything the parent __init__ installed for ngram/suffix SpD.
        if self.is_kv_producer:
            self.drafter = None
        if self.speculative_config and self.speculative_config.method not in (
            "ngram",
            "suffix",
            "draft_model",
            "dflash",
        ):
            raise ValueError(
                "Speculative decoding method "
                f"{self.speculative_config.method} "
                "is not yet supported on QAIC backend."
            )
        if (
            self.speculative_config
            and (
                self.speculative_config.uses_draft_model()
                or self.speculative_config.use_dflash()
            )
            and not self.is_kv_producer
        ):
            # The parent's __init__ creates a GPU proposer (DraftModelProposer or
            # DFlashProposer); override with the QAIC-specific one. Model weights
            # are loaded in load_model() (DFlash also sets tlm_prefill_seq_len there).
            from vllm.config.utils import replace as config_replace  # noqa: PLC0415

            from vllm_qaic.spec_decode.dflash_draft_model import (  # noqa: PLC0415
                QaicDFlashProposer,
            )
            from vllm_qaic.spec_decode.qaic_draft_model import (  # noqa: PLC0415
                QaicDraftModelProposer,
            )

            # Build a VllmConfig for the draft model using the target's config
            # as a base, overriding with draft-specific model/parallel config.
            spec_cfg = self.speculative_config
            draft_config_overrides = {
                "model_config": spec_cfg.draft_model_config,
                "quant_config": None,
            }
            if spec_cfg.use_dflash():
                # Avoid leaking the DLM's tiny prefill_seq_len into the
                # target's scheduler_config.
                draft_config_overrides["scheduler_config"] = deepcopy(
                    self.vllm_config.scheduler_config
                )
            draft_vllm_config = config_replace(
                self.vllm_config,
                **draft_config_overrides,
            )
            _draft_override = (self.vllm_config.additional_config or {}).get(
                "draft_override_qaic_config"
            )
            if _draft_override is not None:
                # Give the draft model its own additional_config dict; cannot mutate
                # the shared parent dict.
                draft_vllm_config = config_replace(
                    draft_vllm_config,
                    additional_config={
                        **(draft_vllm_config.additional_config or {}),
                        "override_qaic_config": _draft_override,
                    },
                )
            self.drafter = (
                QaicDraftModelProposer(draft_vllm_config)
                if spec_cfg.uses_draft_model()
                else QaicDFlashProposer(draft_vllm_config)
            )
        # Extract configuration params
        self.num_kv_heads = self.model_config.get_num_kv_heads(self.parallel_config)
        self.head_size = self.model_config.get_head_size()
        self.execute_model_state: QaicExecuteModelState | None = None
        self._ods_sampling_buffers: dict[str, np.ndarray] = {}
        self._ods_decode_buffers: dict[str, np.ndarray] = {}
        # Undrained AsyncModelRunnerOutput from sample_tokens(). Drained early
        # by the next execute_model()'s synchronize_input_prep() if it needs
        # this batch's exec object back before the engine calls get_output().
        self._pending_output: AsyncModelRunnerOutput | None = None
        self.kv_caches: list[list] = [
            [] for _ in range(vllm_config.scheduler_config.max_num_seqs)
        ]
        self._kv_caches_by_physical_block: list[list] = []
        # kv_cache_layers will be the one registered with nixl/Mooncake
        self.kv_cache_layers: dict[str, torch.Tensor | list[torch.Tensor]] = {}
        self.prefill_bank: QaicPrefillBank | None = None
        self._pending_finished_sending: set[str] = set()
        self._kv_connector_name: str | None = (
            vllm_config.kv_transfer_config.kv_connector
            if vllm_config.kv_transfer_config
            else None
        )
        self.num_decode_tokens = 0
        self.max_decode_tokens = compute_max_decode_tokens(self.speculative_config)
        # Variable-K methods compile K=0 and K=max. Draft-model needs K=0 only
        # on a disaggregated consumer, whose first transferred token has no draft.
        _method = self.speculative_config.method if self.speculative_config else None
        _uses_variable_k = _method in ("ngram", "suffix") or (
            _method == "draft_model" and self.is_kv_consumer
        )
        self.decode_ks: list[int] = (
            [0, self.num_spec_tokens]
            if _uses_variable_k and self.max_decode_tokens > 1
            else [self.num_spec_tokens]
        )
        # DFlash public num_speculative_tokens already excludes the slot-0 bonus
        # token, so the TLM decodes exactly that many spec tokens.
        if _method == "dflash" and self.num_spec_tokens > 0:
            self.decode_ks = [self.num_spec_tokens]
        # active_k is updated each step; defaults to max K until first dispatch.
        self.active_k: int = self.decode_ks[-1]
        # spec dec vars
        self.signal_num_scheduled_tokens: np.ndarray | None = None
        self.arange_mdt: np.ndarray | None = None
        self.tile_arange_mdts: list[np.ndarray] | None = None
        if self.max_decode_tokens > 1:
            self.arange_mdt = np.arange(self.max_decode_tokens)
            self.signal_num_scheduled_tokens = np.zeros(
                (self.max_num_reqs,), dtype=np.int32
            )
            self.tile_arange_mdts = [
                np.tile(self.arange_mdt, bsz) for bsz in range(1, self.max_num_reqs + 1)
            ]
        # Latent state: updated by _prepare_qaic_inputs on every step that has
        # max_decode_tokens > 1 (i.e. when SpD is active). Reads before the
        # first _prepare_qaic_inputs call return 0.
        self.spec_decode_max_seq_len = 0
        # Post-process tensors
        self._postprocess_tensors()

    def _init_device_properties(self) -> None:
        pass

    def _sync_device(self) -> None:
        # AoT mode: QAIC inference is already synchronized via complete_all_inf()
        # before _pool() is called.  No CUDA synchronization is needed or possible.
        pass

    def _postprocess_tensors(self) -> None:
        # Cast below tensors from `int32` -> `int64`; AOT-mode only.
        self.input_ids_cpu = self.input_ids.cpu.to(torch.int64)
        # Alias so that non-SpD code paths referencing self.input_ids.cpu still work
        self.input_ids.cpu = self.input_ids_cpu
        # transform empty values of 0 to -1 to represent padding values in SpD
        token_ids_cpu_tensor = self.input_batch.token_ids_cpu_tensor.to(torch.int64) - 1
        if self.max_decode_tokens > 1:
            # Enlarge token ids table so that spec dec has enough padded tokens
            # for position `max_model_len-1`
            zeros = (
                torch.zeros(
                    (self.max_num_reqs, self.num_spec_tokens),
                    device="cpu",
                    dtype=torch.int64,
                    pin_memory=False,
                )
                - 1
            )
            token_ids_cpu_tensor = torch.cat([token_ids_cpu_tensor, zeros], dim=1)
        self.input_batch.token_ids_cpu_tensor = token_ids_cpu_tensor

        self.input_batch.token_ids_cpu = self.input_batch.token_ids_cpu_tensor.numpy()
        self.input_batch.block_table[0].block_table.cpu = self.input_batch.block_table[
            0
        ].block_table.cpu.to(torch.int64)
        self.input_batch.block_table[0].block_table.np = self.input_batch.block_table[
            0
        ].block_table.cpu.numpy()
        self.positions_np = self.positions.numpy()
        if self.uses_mrope:
            self.mrope_positions_np = self.mrope_positions.np

    def _may_reorder_batch(self, scheduler_output: SchedulerOutput) -> None:
        _, num_decodes, num_decode_tokens = reorder_batch_to_split_decodes_and_prefills(
            self.input_batch, scheduler_output
        )
        self.num_decodes = num_decodes
        self.num_decode_tokens = num_decode_tokens

    def _prepare_input_ids(
        self,
        scheduler_output: SchedulerOutput,
        total_num_scheduled_tokens: int,
        cu_num_tokens: np.ndarray,
    ) -> None:
        """Prepare the input IDs for the current batch.

        Carefully handles the `prev_sampled_token_ids` which can be cached
        from the previous engine iteration, in which case those tokens need
        to be copied into the corresponding slots into input_ids."""
        # Async scheduling case, where some decode requests from the previous
        # iteration won't have entries in input_ids_cpu and need to be copied
        # on the GPU from prev_sampled_token_ids.
        prev_req_id_to_index = self.input_batch.prev_req_id_to_index
        assert prev_req_id_to_index is not None
        sample_flattened_indices: list[int] = []
        spec_flattened_indices: list[int] = []
        prev_common_req_indices: list[int] = []
        prev_draft_token_indices: list[int] = []
        indices_match = True
        max_flattened_index = -1
        total_num_spec_tokens = 0
        scheduled_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        prev_sampled_token_ids = self.input_batch.prev_sampled_token_ids.to(torch.int64)

        for req_id, cur_index in self.input_batch.req_id_to_index.items():
            if (prev_index := prev_req_id_to_index.get(req_id)) is not None:
                prev_common_req_indices.append(prev_index)
                # We need to compute the flattened input_ids index of the
                # last token in each common request.
                draft_len = len(scheduled_spec_tokens.get(req_id, ()))
                total_num_spec_tokens += draft_len
                flattened_index = cu_num_tokens[cur_index].item() - 1
                # example: cu_num_tokens = [2, 5, 8], draft_tokens = [1, 2, 2]
                # sample_flattened_indices = [0, 2, 5]
                # spec_flattened_indices = [1,   3, 4,    6, 7]
                sample_flattened_indices.append(flattened_index - draft_len)
                spec_flattened_indices.extend(
                    range(flattened_index - draft_len + 1, flattened_index + 1)
                )
                start = prev_index * self.num_spec_tokens
                # prev_draft_token_indices is used to find which draft_tokens_id
                # should be copied to input_ids
                # example: prev draft_tokens_id [[1,2], [3,4], [5, 6]]
                # flatten draft_tokens_id [1,2,3,4,5,6]
                # draft_len of each request [1, 2, 1]
                # then prev_draft_token_indices is [0,   2, 3,   4]
                prev_draft_token_indices.extend(range(start, start + draft_len))
                indices_match &= prev_index == flattened_index
                max_flattened_index = max(max_flattened_index, flattened_index)
        num_common_tokens = len(sample_flattened_indices)
        if num_common_tokens == 0:
            # No requests in common with the previous iteration
            # So input_ids.cpu will have all the input ids.
            return
        if indices_match and max_flattened_index == (num_common_tokens - 1):
            # Common-case optimization: the batch is unchanged
            # and no reordering happened.
            # The indices are both the same permutation of 0..N-1 so
            # we can copy directly using a single slice.
            self.input_ids.cpu[:num_common_tokens].copy_(
                prev_sampled_token_ids[:num_common_tokens, 0],
                non_blocking=True,
            )
            if self.enable_prompt_embeds:
                self.is_token_ids.cpu[:num_common_tokens] = True
            return
        # Upload the index tensors asynchronously so the scatter can be non-blocking.
        sampled_tokens_index_tensor = torch.tensor(
            sample_flattened_indices, dtype=torch.int64, pin_memory=self.pin_memory
        ).to(self.device, non_blocking=True)
        prev_common_req_indices_tensor = torch.tensor(
            prev_common_req_indices, dtype=torch.int64, pin_memory=self.pin_memory
        ).to(self.device, non_blocking=True)

        self.input_ids.cpu.scatter_(
            dim=0,
            index=sampled_tokens_index_tensor,
            src=prev_sampled_token_ids[prev_common_req_indices_tensor, 0],
        )

        # Scatter the draft tokens after the sampled tokens are scattered.
        if self._draft_token_ids is None or not spec_flattened_indices:  # type: ignore
            return

        assert isinstance(self._draft_token_ids, torch.Tensor)  # type: ignore[has-type]
        draft_tokens_index_tensor = torch.tensor(
            spec_flattened_indices, dtype=torch.int64, pin_memory=self.pin_memory
        ).to(self.device, non_blocking=True)
        prev_draft_token_indices_tensor = torch.tensor(
            prev_draft_token_indices, dtype=torch.int64, pin_memory=self.pin_memory
        ).to(self.device, non_blocking=True)

        # because input_ids dtype is torch.int32,
        # so convert draft_token_ids to torch.int32 here.
        draft_token_ids = self._draft_token_ids.to(dtype=torch.int32)  # type: ignore

        self.input_ids.cpu.scatter_(
            dim=0,
            index=draft_tokens_index_tensor,
            src=draft_token_ids.flatten()[prev_draft_token_indices_tensor],
        )

    def _determine_active_k(self, scheduler_output: SchedulerOutput) -> int:
        """Return K to use for this decode step.

        With multi-spec (``decode_ks = [0, max_k]``): select K=0 when no
        decode request has proposals for this step; select max_k otherwise.
        With single-spec: always returns the sole K (no-op).
        """
        if len(self.decode_ks) <= 1:
            return self.decode_ks[-1]
        if self.num_decodes == 0:
            # kv_consumer first disagg step: the sequence is classified as
            # prefill by the batch reorder (num_computed < num_prompt), but the
            # decode QPC must run with k=0 because no draft proposals exist yet.
            return 0
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        if spec_tokens and any(len(v) > 0 for v in spec_tokens.values()):
            return self.decode_ks[-1]  # proposals exist → full SpD kernel
        return 0  # no proposals → cheap fallback kernel

    def _num_decode_rows_to_pad(self, num_reqs: int) -> int:
        """Return how many leading request rows execute through the decode QPC."""
        # A consumer can mix ordinary decode requests with newly transferred
        # requests that the scheduler still classifies as prefill. Both groups
        # execute through decode, so every consumer row needs the same MDT shape.
        return num_reqs if self.is_kv_consumer else self.num_decodes

    def _calc_mrope_positions(
        self,
        scheduler_output: SchedulerOutput,
        req_start_offsets: np.ndarray | None = None,
    ) -> None:
        """Fill ``self.mrope_positions`` for the scheduled requests.

        Mirrors GPUModelRunner._calc_mrope_positions (vLLM v0.30.0). The single
        deviation: when ``req_start_offsets`` is given, request ``i``'s slice is
        written starting at ``req_start_offsets[i]`` instead of at a running
        pointer advanced by the scheduler's (unpadded) token counts. QAIC pads
        decode rows to ``active_k + 1`` tokens, so ``positions_np`` and every
        consumer of ``mrope_positions_np`` use the padded layout; a packed write
        would hand each row after a short decode row (and all prefill rows)
        another request's mrope positions. Padded tail slots are left untouched
        (they carry no real tokens and are masked or discarded downstream).
        With ``req_start_offsets=None`` (or no padding) the result is identical
        to upstream.
        """
        mrope_pos_ptr = 0
        for index, req_id in enumerate(self.input_batch.req_ids):
            req = self.requests[req_id]
            assert req.mrope_positions is not None

            if req_start_offsets is not None:
                # QAIC deviation: start at this request's padded offset.
                mrope_pos_ptr = int(req_start_offsets[index])

            num_computed_tokens = self.input_batch.num_computed_tokens_cpu[index]
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            num_prompt_tokens = length_from_prompt_token_ids_or_embeds(
                req.prompt_token_ids, req.prompt_embeds
            )

            if num_computed_tokens + num_scheduled_tokens > num_prompt_tokens:
                prompt_part_len = max(0, num_prompt_tokens - num_computed_tokens)
                completion_part_len = max(0, num_scheduled_tokens - prompt_part_len)
            else:
                prompt_part_len = num_scheduled_tokens
                completion_part_len = 0

            assert num_scheduled_tokens == prompt_part_len + completion_part_len

            if prompt_part_len > 0:
                # prompt's mrope_positions are pre-computed
                dst_start = mrope_pos_ptr
                dst_end = mrope_pos_ptr + prompt_part_len
                src_start = num_computed_tokens
                src_end = num_computed_tokens + prompt_part_len

                self.mrope_positions.cpu[:, dst_start:dst_end] = req.mrope_positions[
                    :, src_start:src_end
                ]
                mrope_pos_ptr += prompt_part_len

            if completion_part_len > 0:
                # compute completion's mrope_positions on-the-fly
                dst_start = mrope_pos_ptr

                assert req.mrope_position_delta is not None
                MRotaryEmbedding.get_next_input_positions_tensor(
                    out=self.mrope_positions.np,
                    out_offset=dst_start,
                    mrope_position_delta=req.mrope_position_delta,
                    context_len=num_computed_tokens + prompt_part_len,
                    num_new_tokens=completion_part_len,
                )

                mrope_pos_ptr += completion_part_len

    def _pool(
        self,
        hidden_states: torch.Tensor,
        num_scheduled_tokens: int,
        num_scheduled_tokens_np: np.ndarray,
        kv_connector_output: KVConnectorOutput | None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        if (
            not self.model.is_qaic_pooler and self.model.task != "classify"
        ):  # for CPU based embed pooling, use GPU model runner's _pool
            # Force synchronous path: AsyncGPUPoolingModelRunnerOutput requires
            # CUDA streams which are not available on QAIC hardware.  The QAIC
            # async scheduling for pooling is handled at a higher level by
            # QaicAsyncPoolingModelRunnerOutput, so _pool() itself must always
            # be synchronous.
            orig_async = bool(getattr(self, "use_async_scheduling", False))
            self.use_async_scheduling = False
            try:
                result = super()._pool(
                    hidden_states,
                    num_scheduled_tokens,
                    num_scheduled_tokens_np,
                    kv_connector_output,
                )
            finally:
                self.use_async_scheduling = orig_async
            return result

        # For QAIC based pooler OR classify task (CPU or QAIC),
        # model outputs are already pooled — wrap directly in ModelRunnerOutput.
        num_reqs_qaicpooler = self.input_batch.num_reqs
        assert num_reqs_qaicpooler == len(self.input_batch.pooling_params), (
            "Either all or none of the requests in a batch must be pooling request"
        )
        hidden_states_qaicpooler = hidden_states[:num_reqs_qaicpooler]
        seq_lens_qaicpooler = self.optimistic_seq_lens_cpu[:num_reqs_qaicpooler]

        pooling_metadata_qaicpooler = self.input_batch.get_pooling_metadata()
        pooling_metadata_qaicpooler.build_pooling_cursor(
            num_scheduled_tokens_np,
            seq_lens_qaicpooler,
            device=hidden_states_qaicpooler.device,
        )

        finished_mask_qaicpooler = [
            seq_len == prompt_len
            for seq_len, prompt_len in zip(
                seq_lens_qaicpooler,
                pooling_metadata_qaicpooler.prompt_lens,
                strict=False,
            )
        ]

        model_runner_output = ModelRunnerOutput(
            req_ids=self.input_batch.req_ids.copy(),
            req_id_to_index=self.input_batch.req_id_to_index.copy(),
            kv_connector_output=kv_connector_output,
        )

        if not any(finished_mask_qaicpooler):
            model_runner_output.pooler_output = [None] * num_reqs_qaicpooler
            return model_runner_output

        model_runner_output.pooler_output = [
            out if include else None
            for out, include in zip(
                hidden_states_qaicpooler, finished_mask_qaicpooler, strict=False
            )
        ]

        return model_runner_output

    def _prepare_qaic_inputs(
        self,
        scheduler_output: SchedulerOutput,
        num_scheduled_tokens: np.ndarray,
    ) -> SpecDecodeMetadata:
        """
        :return: SpecDecodeMetadata
        """
        total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        assert total_num_scheduled_tokens > 0
        num_reqs = self.input_batch.num_reqs
        assert num_reqs > 0

        # Save actual counts for filtering logits later
        if self.max_decode_tokens > 1:
            # Keep original scheduler token counts for all active requests.
            # Decode rows are later used for QAIC decode-logit masking, and this
            # full vector is also used to compute GPU-like max_seq_len.
            self.signal_num_scheduled_tokens[:num_reqs] = num_scheduled_tokens[  # type: ignore[index]
                :num_reqs
            ]
            # Pad decode requests to active_k+1 tokens (1 for K=0 fallback,
            # max_decode_tokens for the full SpD kernel).
            num_pad_reqs = self._num_decode_rows_to_pad(num_reqs)
            num_scheduled_tokens[:num_pad_reqs] = self.active_k + 1
            total_num_scheduled_tokens = np.sum(num_scheduled_tokens)

        # Get request indices.
        # num_scheduled_tokens, [2, 5, 3]
        # E.g., [2, 5, 3] -> [0, 0, 1, 1, 1, 1, 1, 2, 2, 2]
        req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)
        cu_num_tokens = self._get_cumsum_and_arange(
            num_scheduled_tokens, self.query_pos.np
        )
        self.cu_num_tokens = cu_num_tokens
        total_tokens = cu_num_tokens[-1]
        self.positions_np[:total_tokens] = (
            self.input_batch.num_computed_tokens_cpu[req_indices]
            + self.query_pos.np[:total_tokens]
        )
        positions_np = self.positions_np[:total_tokens]
        if self.uses_mrope:
            # Write mrope positions in the same (padded) layout as positions_np.
            self._calc_mrope_positions(
                scheduler_output,
                req_start_offsets=(
                    cu_num_tokens[:num_reqs] - num_scheduled_tokens[:num_reqs]
                ),
            )

        token_indices = (
            positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
        )
        torch.index_select(
            self.input_batch.token_ids_cpu_tensor.flatten(),
            0,
            torch.from_numpy(token_indices),
            out=self.input_ids.cpu[:total_num_scheduled_tokens],
        )
        self.batch_indices = (
            self.input_batch.block_table[0].get_numpy_array()[:num_reqs, 0] - 1
        )

        if "block_table" in self.model.session.input_names:
            # Compute block_table and slot_mapping from vLLM's block management
            # block_table: (num_reqs, max_num_blocks_per_req)
            self.block_table = (
                self.input_batch.block_table[0].get_numpy_array()[:num_reqs] - 1
            )
            block_size = self.cache_config.block_size
            # Compute per-request slot_id:
            num_computed = self.input_batch.num_computed_tokens_cpu[:num_reqs]
            self.slot_id = (num_computed % block_size).astype(np.int64)

        torch.add(
            self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs],
            torch.from_numpy(num_scheduled_tokens),
            out=self.optimistic_seq_lens_cpu[:num_reqs],
        )
        self.optimistic_seq_lens_cpu[num_reqs:].fill_(0)
        # Compute max_seq_len if SpD
        if self.max_decode_tokens > 1:
            # value matches GPU SpecDecodeCommonAttnMetadata.max_seq_len
            self.spec_decode_max_seq_len = int(
                np.max(
                    self.input_batch.num_computed_tokens_cpu[:num_reqs]
                    + self.signal_num_scheduled_tokens[:num_reqs]  # type: ignore[index]
                )
            )
        num_tokens = [self.requests[r].num_tokens for r in self.input_batch.req_ids]
        num_tokens_np = np.array(num_tokens, dtype=np.int32)

        self.discard_request_mask.np[:num_reqs] = (
            self.optimistic_seq_lens_cpu[:num_reqs].numpy() < num_tokens_np
        )
        if self.input_batch.prev_sampled_token_ids is not None:
            self._prepare_input_ids(
                scheduler_output, num_scheduled_tokens, cu_num_tokens
            )

        spec_decode_metadata = None
        use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
        if use_spec_decode:
            num_draft_tokens = np.zeros(num_reqs, dtype=np.int32)
            for (
                req_id,
                draft_token_ids,
            ) in scheduler_output.scheduled_spec_decode_tokens.items():
                req_idx = self.input_batch.req_id_to_index[req_id]
                num_draft_tokens[req_idx] = len(draft_token_ids)
            spec_decode_metadata = self._calc_spec_decode_metadata(
                num_draft_tokens, cu_num_tokens
            )
        return spec_decode_metadata

    def _calc_spec_decode_metadata(
        self,
        num_draft_tokens: np.ndarray,
        cu_num_scheduled_tokens: np.ndarray,
    ) -> SpecDecodeMetadata:
        num_sampled_tokens = num_draft_tokens + 1
        # Use a temporary buffer for the batched arange output to avoid
        # corrupting self.arange_np (which _get_cumsum_and_arange reads from).
        arange_buf = np.empty_like(self.arange_np)
        cu_num_sampled_tokens = self._get_cumsum_and_arange(
            num_sampled_tokens, arange_buf, cumsum_dtype=np.int32
        )
        bonus_logits_indices = cu_num_sampled_tokens - 1
        cu_num_draft_tokens = self._get_cumsum_and_arange(
            num_draft_tokens, arange_buf, cumsum_dtype=np.int32
        )
        total_draft = int(cu_num_draft_tokens[-1]) if cu_num_draft_tokens.size else 0
        arange = arange_buf[:total_draft]
        target_logits_indices = np.repeat(
            cu_num_sampled_tokens - num_sampled_tokens, num_draft_tokens
        )
        target_logits_indices += arange

        # Compute draft_token_indices in the PADDED space.
        # These are used to extract draft_token_ids from the padded input_ids_cpu.
        # QAIC pads each decode request to max_decode_tokens
        num_reqs = num_draft_tokens.size
        sig_counts = self.signal_num_scheduled_tokens[:num_reqs]  # type: ignore[index]
        num_pads = self.max_decode_tokens - sig_counts
        cu_num_pads = np.cumsum(num_pads)
        draft_token_indices = np.repeat(
            (cu_num_sampled_tokens - num_sampled_tokens) + (cu_num_pads - num_pads),
            num_draft_tokens,
        )
        draft_token_indices += arange

        # TODO: Optimize the CPU -> GPU copy.
        cu_num_draft_tokens = torch.from_numpy(cu_num_draft_tokens).to(
            self.device, non_blocking=True
        )
        cu_num_sampled_tokens = torch.from_numpy(cu_num_sampled_tokens).to(
            self.device, non_blocking=True
        )
        target_logits_indices = torch.from_numpy(target_logits_indices).to(
            self.device, non_blocking=True
        )
        bonus_logits_indices = torch.from_numpy(bonus_logits_indices).to(
            self.device, non_blocking=True
        )
        # Compute the draft token ids from the padded input_ids_cpu layout.
        # draft_token_indices:      [  1,   2,   3, 105, 106, 208]
        draft_token_ids = self.input_ids_cpu[draft_token_indices + 1]
        metadata = SpecDecodeMetadata(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=num_draft_tokens.tolist(),
            cu_num_draft_tokens=cu_num_draft_tokens,
            cu_num_sampled_tokens=cu_num_sampled_tokens,
            target_logits_indices=target_logits_indices,
            bonus_logits_indices=bonus_logits_indices,
            logits_indices=None,
        )
        return metadata

    @contextmanager
    def synchronize_input_prep(self):
        if (
            self.use_async_scheduling
            and self._pending_output is not None
            and not self.is_kv_producer
        ):
            # Drain the previous batch's exec object. For kv producer drain only if
            # there are no available exec objs.
            self._pending_output.get_output()

        yield

    def kv_connector_no_forward(
        self, scheduler_output: SchedulerOutput, vllm_config: VllmConfig
    ) -> ModelRunnerOutput:
        """
        Need to override this function as the base class doesn't know of
        our prefill bank in case Nixl/Mooncake is being used
        """
        with (
            set_forward_context(None, vllm_config),
            self.maybe_get_kv_connector_output(
                scheduler_output,
                wait_for_save=False,
                # Async kv producers receive connector metadata
                # when save_kv_layer is called. This path has no
                # forward & saves immediately. so preserve the
                # scheduler metadata here
                connector_metadata=scheduler_output.kv_connector_metadata,
            ) as kv_connector_output,
        ):
            pass
        if self.prefill_bank is not None and kv_connector_output is not None:
            self._merge_pending_finished_sending(kv_connector_output)
            self.prefill_bank.mark_finished(kv_connector_output.finished_sending or ())

        return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

    def _reserve_prefill_bank(
        self,
        physical_block_ids: np.ndarray,
        req_ids: list[str],
    ) -> None:
        """
        Reserve physical block ids for req_ids for NixlConnector:Pull mode
        """
        for qpc_slot, (physical_block_id, req_id) in enumerate(
            zip(physical_block_ids, req_ids, strict=True)
        ):
            physical_block = int(physical_block_id) + 1
            if self.prefill_bank is not None:
                self.prefill_bank.reserve(
                    physical_block, req_id, self._drain_prefill_bank
                )
            self.kv_caches[qpc_slot] = self._kv_caches_by_physical_block[physical_block]

    def _drain_prefill_bank(self) -> None:
        """
        Utility function to drain/free the prefill bankk
        """
        if (
            self.prefill_bank is None
            or not self.is_kv_producer
            or not has_kv_transfer_group()
        ):
            return
        finished_sending, _ = get_kv_transfer_group().get_finished(set())
        if not finished_sending:
            return
        # since we're marking a request as finished out of order of scheduler step
        # let's store the request's metadata
        self.prefill_bank.mark_finished(finished_sending)
        self._pending_finished_sending.update(finished_sending)

    def _merge_pending_finished_sending(
        self,
        kv_connector_output: KVConnectorOutput | None,
    ) -> None:
        if kv_connector_output is None or not self._pending_finished_sending:
            return
        if kv_connector_output.finished_sending is None:
            kv_connector_output.finished_sending = set()
        # Let vllm scheduiler to eliminate the resources for the prefill requests
        # which we have marked as finished out of scheduler loop
        kv_connector_output.finished_sending.update(self._pending_finished_sending)
        self._pending_finished_sending.clear()

    def create_logits_np(self, batch_size, vocab_size, num_decode_tokens: int = 1):
        # Match the QPC logits output binding dtype (float16 for mxfp6/mxint8
        # models, float32 for full-precision). The read-back hidden_states are
        # upcast to float32 before sampling in _compute_hidden_states_and_logits.
        _dtype = getattr(self.model, "logits_dtype", np.float32)  # type: ignore[has-type]
        if num_decode_tokens > 1:
            return np.empty((batch_size, num_decode_tokens, vocab_size), dtype=_dtype)
        if self.model.logits_ndim == 3:  # type: ignore[has-type]
            return np.empty((batch_size, 1, vocab_size), dtype=_dtype)
        return np.empty((batch_size, vocab_size), dtype=_dtype)

    def complete_all_inf(
        self, pending_prefill_exec_queue: Queue | None, num_decodes: int | None
    ):
        if pending_prefill_exec_queue is not None:
            while not pending_prefill_exec_queue.empty():
                exec_obj_idx = pending_prefill_exec_queue.get(
                    timeout=self.model.async_scheduling_exec_timeout  # type: ignore
                )
                self.model.complete_inf(exec_obj_idx, True)  # type: ignore[has-type]
        # kv_consumer runs decode on last prompt token as well
        if (num_decodes is not None and num_decodes > 0) or self.is_kv_consumer:
            self.model.complete_inf(self.model.decode_execObj_idx, False)  # type: ignore
        if self._kv_publish_pending_vids is not None:
            self._kv_staging_copy(self._kv_publish_pending_vids, to_canonical=True)
            self._kv_publish_pending_vids = None

    def _compute_hidden_states_and_logits(
        self,
        hidden_states_decode,
        hidden_states_prefill,
        num_decodes,
        spec_decode_metadata=None,
    ):
        # Decode a raw BF16 storage view only when the QPC logits binding is BF16.
        qaic_model = cast("QaicCausalLM", self.model)
        if hidden_states_decode is not None:
            hidden_states_decode = qaic_model.to_host_array(
                "logits", hidden_states_decode
            )
        if hidden_states_prefill is not None:
            hidden_states_prefill = qaic_model.to_host_array(
                "logits", hidden_states_prefill
            )
        if (
            hidden_states_decode is not None
            and self.max_decode_tokens > 1
            and self.active_k > 0
        ):
            # SpD: hidden_states_decode has shape (decode_bsz, active_k+1, vocab).
            # Reshape to 2D and apply garbage-logit mask to remove padding positions.
            active_mdt = self.active_k + 1
            dec_flat = hidden_states_decode[:num_decodes].reshape(
                num_decodes * active_mdt, -1
            )
            assert self.tile_arange_mdts is not None
            tile_arange_mdt = self.tile_arange_mdts[num_decodes - 1]
            # When there are active draft proposals, derive signal_num_decode_tokens
            # from spec_decode_metadata.num_draft_tokens (numerically equivalent to
            # signal_num_scheduled_tokens but avoids a separate array lookup).
            # On the first decode step — no proposals yet — fall back to
            # signal_num_scheduled_tokens.
            if spec_decode_metadata is not None:
                num_draft_arr = np.array(
                    spec_decode_metadata.num_draft_tokens[:num_decodes], dtype=np.int32
                )
                signal_num_decode_tokens = 1 + num_draft_arr
            else:
                signal_num_decode_tokens = self.signal_num_scheduled_tokens[  # type: ignore[index]
                    :num_decodes
                ]
            signal_repeated = np.repeat(signal_num_decode_tokens, active_mdt)
            mask = tile_arange_mdt < signal_repeated
            hidden_states_decode = dec_flat[mask]  # (total_signal_tokens, vocab)

        if hidden_states_prefill is not None and hidden_states_decode is not None:
            if self.max_decode_tokens > 1 and self.active_k > 0:
                # SpD with K>0: garbage masking applied, shape (signal_tokens, vocab)
                dec_tensor = torch.from_numpy(hidden_states_decode)
            else:
                # K=0 fallback or nospec: shape is (bsz, 1, vocab) → squeeze to 2D
                dec_tensor = torch.from_numpy(
                    hidden_states_decode[:num_decodes].squeeze(1)
                )
            hidden_states_prefill = torch.from_numpy(hidden_states_prefill.squeeze(1))
            hidden_states = torch.cat((dec_tensor, hidden_states_prefill), dim=0)
        else:
            if hidden_states_prefill is not None:
                hidden_states = torch.from_numpy(hidden_states_prefill.squeeze(1))
            elif self.max_decode_tokens > 1 and self.active_k > 0:
                # SpD with K>0: already garbage-masked to 2D (signal_tokens, vocab)
                hidden_states = torch.from_numpy(hidden_states_decode)
            else:
                hidden_states = torch.from_numpy(
                    hidden_states_decode[:num_decodes].squeeze(1)
                )
        logits = self.model.compute_logits(hidden_states)  # type: ignore[has-type]
        return hidden_states, logits

    def _mm_preprocess(
        self,
        scheduler_output: SchedulerOutput,
    ) -> list[dict]:
        mm_kwargs_list = []
        is_encoder_decoder = self.model_config.is_encoder_decoder
        if is_encoder_decoder:
            for req in scheduler_output.scheduled_new_reqs:
                if len(req.mm_features) != 1 or req.mm_features[0].data is None:
                    raise ValueError(
                        "Encoder-decoder models require exactly one multimodal input "
                        f"with non-None data, got {len(req.mm_features)} features."
                    )
                mm_data = req.mm_features[0].data.get_data()
                _res = self.model.parse_and_validate_multimodal_raw_input(  # type: ignore
                    **mm_data
                )
                mm_kwargs, _ = _res
                mm_kwargs_list.append(mm_kwargs)
        else:
            with self.maybe_get_ec_connector_output(
                scheduler_output,
                encoder_cache=self.encoder_cache,
            ):
                self._execute_mm_encoder(scheduler_output)
                prefill_req_ids = self.input_batch.req_ids[self.num_decodes :]
                mm_embeds = self._gather_mm_embeddings(
                    scheduler_output, req_ids=prefill_req_ids
                )
            for mm_embed in mm_embeds:
                _kw = self.model.prepare_embedding_mm_kwargs(mm_embed)  # type: ignore
                mm_kwargs_list.append(_kw)
        return mm_kwargs_list

    def _prepare_ods_sampling_params(
        self,
    ) -> tuple[dict[str, np.ndarray] | None, dict[str, np.ndarray]]:
        sampling_metadata = self.input_batch.sampling_metadata
        num_reqs = self.input_batch.num_reqs
        num_decode_reqs = num_reqs if self.is_kv_consumer else self.num_decodes
        if not self._ods_sampling_buffers:
            # Request-static values are views into InputBatch; the rest are reused.
            batch, bsz = self.input_batch, self.model.decode_bsz
            self._ods_sampling_buffers = {
                "temperatures": batch.temperature_cpu[:bsz].reshape(-1, 1),
                "top_ps": batch.top_p_cpu[:bsz].reshape(-1, 1),
                "repetition_penalties": batch.repetition_penalties_cpu[:bsz].reshape(
                    -1, 1
                ),
                "presence_penalties": batch.presence_penalties_cpu[:bsz].reshape(-1, 1),
                "top_ks": np.empty((bsz, 1), dtype=np.int32),
                "min_ps": np.empty((bsz, 1), dtype=np.float32),
                "random_numbers": np.empty(
                    (bsz, self.model.max_top_k_ids), dtype=np.float32
                ),
            }
            self._ods_decode_buffers = {
                name: np.empty_like(value)
                for name, value in self._ods_sampling_buffers.items()
            }
            if self.is_kv_consumer:
                self._ods_decode_buffers["last_accepted_output_tokens"] = np.empty(
                    (bsz, 1), dtype=np.int64
                )
        params = self._ods_sampling_buffers
        # InputBatch converts unrestricted top-k to vocab_size; clamp for ODS.
        np.minimum(
            self.input_batch.top_k_cpu[:num_reqs],
            self.model.max_top_k_ids,
            out=params["top_ks"][:num_reqs, 0],
        )
        for slot, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
            sampling = self.requests[req_id].sampling_params
            params["min_ps"][slot, 0] = sampling.min_p
            if sampling.frequency_penalty:
                logger.warning_once(
                    "frequency_penalty is not supported by the QEff sampler and is "
                    "ignored with on-device sampling."
                )

        # Refresh draws in place every step using each active slot's generator.
        for slot in range(num_reqs):
            torch.rand(
                self.model.max_top_k_ids,
                generator=sampling_metadata.generators.get(slot),
                dtype=torch.float32,
                out=torch.from_numpy(params["random_numbers"][slot]),
            )
        decode_params = None
        if num_decode_reqs:
            # Decode rows cycle through the active requests to fill the fixed QPC batch.
            decode_params = self._ods_decode_buffers
            rows = np.arange(self.model.decode_bsz) % num_decode_reqs
            for name, value in params.items():
                np.take(value[:num_decode_reqs], rows, axis=0, out=decode_params[name])
            if self.is_kv_consumer:
                sentinel = np.iinfo(np.int32).max
                accepted = decode_params["last_accepted_output_tokens"]
                accepted.fill(sentinel)
                accepted[:num_reqs, 0] = self.input_ids.cpu.numpy()[:num_reqs]
                # Replaying the last prompt token must not count as generated text.
                first_step = (
                    self.input_batch.num_computed_tokens_cpu[:num_reqs]
                    < self.input_batch.num_prompt_tokens[:num_reqs]
                )
                accepted[np.flatnonzero(first_step), 0] = sentinel
        prefill_params = {
            key: values[self.num_decodes : num_reqs] for key, values in params.items()
        }
        return decode_params, prefill_params

    def _dummy_ods_sampling_params(self, batch_size: int) -> dict[str, np.ndarray]:
        scalar_shape = (batch_size, 1)
        # Neutral warmup values: zero top-p or penalties yield inf/0 sampler logits.
        return {
            "temperatures": np.ones(scalar_shape, dtype=np.float32),
            "top_ks": np.full(scalar_shape, self.model.max_top_k_ids, dtype=np.int32),
            "top_ps": np.ones(scalar_shape, dtype=np.float32),
            "min_ps": np.zeros(scalar_shape, dtype=np.float32),
            "repetition_penalties": np.ones(scalar_shape, dtype=np.float32),
            "presence_penalties": np.zeros(scalar_shape, dtype=np.float32),
            "random_numbers": np.random.default_rng(0)
            .random((batch_size, self.model.max_top_k_ids))
            .astype(np.float32),
        }

    @staticmethod
    def _strip_waiting_spec_padding(
        scheduler_output: SchedulerOutput,
    ) -> SchedulerOutput:
        """Drop vLLM >= 0.30's ``-1`` placeholder drafts on waiting requests.

        A waiting request with one token left (disagg consumer after the KV
        transfer, or a full prefix-cache hit) is padded to ``1 + K``; QAIC runs
        it with the K=0 decode kernel. Returns a shallow copy because the
        scheduler may share this object and rolls back from its padded view.
        """
        spec = scheduler_output.scheduled_spec_decode_tokens
        if not spec:
            return scheduler_output
        # Only running requests carry real drafts.
        waiting = {r.req_id for r in scheduler_output.scheduled_new_reqs}
        waiting |= scheduler_output.scheduled_cached_reqs.resumed_req_ids
        padded = [r for r in waiting if r in spec and all(t == -1 for t in spec[r])]
        if not padded:
            return scheduler_output
        spec = dict(spec)
        num_scheduled = dict(scheduler_output.num_scheduled_tokens)
        total = scheduler_output.total_num_scheduled_tokens
        num_pads = {}
        for req_id in padded:
            num_pads[req_id] = len(spec.pop(req_id))
            num_scheduled[req_id] -= num_pads[req_id]
            total -= num_pads[req_id]
        stripped = replace(
            scheduler_output,
            num_scheduled_tokens=num_scheduled,
            total_num_scheduled_tokens=total,
            scheduled_spec_decode_tokens=spec,
        )
        # The scheduler built the grammar bitmask from the padded drafts.
        stripped.qaic_spec_padding = num_pads  # type: ignore[attr-defined]
        return stripped

    @staticmethod
    def _unpad_grammar_output(
        scheduler_output: SchedulerOutput, grammar_output: GrammarOutput
    ) -> GrammarOutput:
        """Drop the grammar bitmask rows of drafts removed by the padding strip."""
        num_pads = getattr(scheduler_output, "qaic_spec_padding", None)
        if not num_pads:
            return grammar_output
        spec = scheduler_output.scheduled_spec_decode_tokens
        keep: list[int] = []
        row = 0
        for req_id in grammar_output.structured_output_request_ids:
            num_rows = 1 + len(spec.get(req_id, ()))
            keep.extend(range(row, row + num_rows))
            row += num_rows + num_pads.get(req_id, 0)
        return replace(
            grammar_output, grammar_bitmask=grammar_output.grammar_bitmask[keep]
        )

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        if self.speculative_config is not None:
            scheduler_output = self._strip_waiting_spec_padding(scheduler_output)
        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        with (
            record_function_or_nullcontext("qaic_model_runner: preprocess"),
            self.synchronize_input_prep(),
        ):
            if self.execute_model_state is not None:
                raise RuntimeError(
                    "State error: sample_tokens() must be called "
                    "after execute_model() returns None."
                )

            if self.model.is_vision_encoder:
                # Defer freeing encoder_cache until after the encoder runs, and
                # skip hashes (re)scheduled this same step, so a just-encoded
                # entry isn't dropped before _gather_mm_embeddings reads it.
                saved_free_hashes = list(scheduler_output.free_encoder_mm_hashes)
                scheduler_output.free_encoder_mm_hashes.clear()
                self._update_states(scheduler_output)
                scheduled_mm_hashes, _, _ = self._batch_mm_inputs_from_scheduler(
                    scheduler_output
                )
                scheduled_mm_hashes = set(scheduled_mm_hashes)
                self._execute_mm_encoder(scheduler_output)
                for mm_hash in saved_free_hashes:
                    if mm_hash not in scheduled_mm_hashes:
                        self.encoder_cache.pop(mm_hash, None)
                # Gather the encoder outputs that _execute_mm_encoder placed in
                # the encoder cache; pass all req_ids since every request in this
                # batch is a vision-encoder pooling request.
                mm_embeds = self._gather_mm_embeddings(
                    scheduler_output,
                    req_ids=self.input_batch.req_ids,
                    for_pooling_output=True,
                )
                return self.make_encoder_model_runner_output(mm_embeds)

            self._update_states(scheduler_output)

            if not num_scheduled_tokens:
                if not has_kv_transfer_group():
                    # Return empty ModelRunnerOutput if there's no work to do.
                    return EMPTY_MODEL_RUNNER_OUTPUT

                return self.kv_connector_no_forward(scheduler_output, self.vllm_config)

            req_ids = self.input_batch.req_ids
            tokens = [scheduler_output.num_scheduled_tokens[i] for i in req_ids]
            num_scheduled_tokens_np = np.array(tokens, dtype=np.int32)

            # Variable-K: determine active K BEFORE _prepare_qaic_inputs,
            # which uses self.active_k to pad decode requests.
            self.active_k = self._determine_active_k(scheduler_output)
            if len(self.decode_ks) > 1:
                # Multi-spec: propagate the per-step active_k to the model so
                # _run_decode dispatches to the correct per-K buffer.
                # Single-spec: model.active_k stays at its init default (max K);
                # no update needed.
                self.model.active_k = self.active_k

            # Prepare inputs
            spec_decode_metadata = self._prepare_qaic_inputs(
                scheduler_output, num_scheduled_tokens_np
            )

            # Split positions and inputs into decode and prefill
            # Variable-K: num_decode_tokens = num_decodes * (active_k + 1)
            self.num_decode_tokens = self.num_decodes * (self.active_k + 1)
            if self.max_decode_tokens > 1:
                # SpD pads decode slots; recompute total scheduled token count
                num_scheduled_tokens = int(num_scheduled_tokens_np.sum())

            # Note: Disagg consumer runs decode on the last prompt token
            # decode arrays
            input_ids = self.input_ids.cpu.numpy()
            decode_input_ids: np.ndarray = (
                input_ids[: self.num_decode_tokens]
                if not self.is_kv_consumer
                else input_ids[:num_scheduled_tokens]
            )
            if self.uses_mrope:
                # Concatenate mrope positions with positions
                # because for models that use mrope,
                # QEfficient requires position ids to be (4, batch_size, seq_len)
                # while mrope is (3, batch_size, seq_len)
                _decode_tokens_end = (
                    self.num_decode_tokens
                    if not self.is_kv_consumer
                    else num_scheduled_tokens
                )
                decode_positions: np.ndarray = np.concatenate(
                    [
                        self.positions_np[:_decode_tokens_end][np.newaxis],
                        self.mrope_positions_np[:, :_decode_tokens_end],
                    ],
                    axis=0,
                )
            else:
                decode_positions = (
                    self.positions_np[: self.num_decode_tokens]
                    if not self.is_kv_consumer
                    else self.positions_np[:num_scheduled_tokens]
                )
            # Rows executed through the decode QPC; must match decode_input_ids.
            # A kv_consumer runs every request through decode, including ones the
            # reorder classifies as prefill (num_computed < num_prompt), so this
            # cannot be self.num_decodes (that gave a (0, 4) block_table and
            # _run_decode failed with "could not broadcast (0,4) into (1,4)").
            num_decode_rows = self._num_decode_rows_to_pad(self.input_batch.num_reqs)
            paged_kv = "block_table" in self.model.session.input_names
            decode_block_ids: np.ndarray = (
                self.batch_indices[: self.num_decodes]
                if not self.is_kv_consumer
                else self.batch_indices[:num_scheduled_tokens]
            )
            if paged_kv and self.is_kv_consumer:
                # Paged KV: batch_index is the decode row and the KV location comes
                # from block_table. batch_indices holds each request's first physical
                # page, which is not a batch row (e.g. page 1 with batch size 1).
                decode_block_ids = np.arange(num_decode_rows, dtype=np.int64)
            if paged_kv:
                # Match block-table rows to the decode inputs. A KV consumer runs
                # every scheduled token through decode, including a request that
                # vLLM's reorder puts in the short_extend bucket after a remote load.
                num_decode_rows = decode_block_ids.shape[0]
                decode_block_table: np.ndarray | None = self.block_table[
                    :num_decode_rows
                ]
                decode_slot_ids: np.ndarray | None = self.slot_id[:num_decode_rows]
            else:
                decode_block_table, decode_slot_ids = None, None

            if self.max_decode_tokens > 1:
                padding_mask = decode_input_ids == -1
                if self.speculative_config.use_dflash():
                    # Token-table padding may contain rejected or previous-request IDs.
                    query_positions = self.query_pos.np[: self.num_decode_tokens]
                    scheduled_tokens = cast(
                        np.ndarray, self.signal_num_scheduled_tokens
                    )[: self.num_decodes]
                    decode_limits = np.repeat(scheduled_tokens, self.active_k + 1)
                    padding_mask |= query_positions >= decode_limits
                decode_positions[..., padding_mask] = -1

            # prefill arrays
            prefill_input_ids: np.ndarray = input_ids[
                self.num_decode_tokens : num_scheduled_tokens
            ]
            if self.uses_mrope:
                prefill_positions: np.ndarray = np.concatenate(
                    [
                        self.positions_np[
                            self.num_decode_tokens : num_scheduled_tokens
                        ][np.newaxis],
                        self.mrope_positions_np[
                            :, self.num_decode_tokens : num_scheduled_tokens
                        ],
                    ],
                    axis=0,
                )
            else:
                prefill_positions = self.positions_np[
                    self.num_decode_tokens : num_scheduled_tokens
                ]
            prefill_block_ids: np.ndarray = self.batch_indices[self.num_decodes :]
            prefill_cum_sum = (
                self.cu_num_tokens[self.num_decodes :] - self.num_decode_tokens
            )

            prefill_is_partial = self.discard_request_mask.np[
                self.num_decodes : self.input_batch.num_reqs
            ]
            discard_request_mask_np = self.discard_request_mask.np[
                : self.input_batch.num_reqs
            ].copy()
            if "block_table" in self.model.session.input_names:
                prefill_block_table: np.ndarray | None = self.block_table[
                    self.num_decodes : self.input_batch.num_reqs
                ]
                prefill_slot_ids: np.ndarray | None = self.slot_id[
                    self.num_decodes : self.input_batch.num_reqs
                ]
            else:
                prefill_block_table, prefill_slot_ids = None, None

            # mm_kwargs_list is only needed for prefill requests; skip preprocessing
            # entirely when there are no prefills or the model has no mm inputs.
            if self.supports_mm_inputs and prefill_input_ids.size > 0:
                mm_kwargs_list = self._mm_preprocess(scheduler_output)
                num_prefill_reqs = len(self.input_batch.req_ids) - self.num_decodes
                assert len(mm_kwargs_list) == num_prefill_reqs
            else:
                mm_kwargs_list = None

        native_kv_cache_info = self.native_kv_cache_info  # type: ignore[has-type]
        if self._canon_by_idx:
            self._kv_staging_copy(self._kv_fetch_vids(scheduler_output), to_canonical=False)
        with (
            set_forward_context(
                None,
                self.vllm_config,
                num_tokens=scheduler_output.total_num_scheduled_tokens,
            ),
            record_function_or_nullcontext("qaic_model_runner: forward"),
            self.maybe_get_kv_connector_output(
                scheduler_output,
                kv_cache_info=self.kv_cache_info,  # type: ignore[has-type]
                native_kv_cache_info=native_kv_cache_info,
                defer_save=self.is_async_kv_producer,
            ) as kv_connector_output,
        ):
            callback = get_forward_context().additional_kwargs.get(
                "cleanup_callback", None
            )
            # Run Decode & Prefill requests separately
            # Note: The np buffer should have a lifecycle longer than
            # waitForCompletion to avoid SEGFAULT
            hidden_states_decode = None
            hidden_states_prefill = None
            pending_prefill_exec_queue = None

            num_reqs = self.input_batch.num_reqs
            decode_lora_ids = None
            prefill_lora_ids = None
            if self.lora_config:
                req_lora_mapping = self.input_batch.request_lora_mapping[:num_reqs]
                decode_lora_ids = req_lora_mapping[:num_decode_rows].astype(np.int64)
                prefill_lora_ids = req_lora_mapping[self.num_decodes :].astype(np.int64)

            _dflash_prefill = (
                self.speculative_config is not None
                and self.speculative_config.use_dflash()
                and not self.is_kv_producer
            )

            sampling_params_decode = sampling_params_prefill = None
            if self.model.include_sampler:
                (
                    sampling_params_decode,
                    sampling_params_prefill,
                ) = self._prepare_ods_sampling_params()

            ods_next_token = None
            if self.model.include_sampler:
                # Keep ordered prefill chunks alive; merge their final token per row.
                ods_next_token = self.model.decode_next_tokens
                ods_next_token["next_tokens"].fill(-1)
                ods_next_token["_prefill_sources"] = []
                if self.model.return_pdfs:
                    ods_next_token["probs"].fill(0)
                    ods_next_token["_prefill_probs_sources"] = []

            if prefill_input_ids.size > 0:
                penalty_token_ids = None
                if self.is_kv_consumer and self.model.include_sampler:
                    penalty_token_ids = [
                        (
                            self.requests[req_id].prompt_token_ids or [],
                            self.requests[req_id].output_token_ids,
                        )
                        for req_id in self.input_batch.req_ids[
                            self.num_decodes : num_reqs
                        ]
                    ]
                prefill_req_ids = self.input_batch.req_ids[self.num_decodes : num_reqs]
                qaic_prefill_slot_ids = np.arange(
                    len(prefill_req_ids),
                    dtype=prefill_block_ids.dtype,
                )
                if self._kv_connector_name == "NixlConnector":
                    self._reserve_prefill_bank(prefill_block_ids, prefill_req_ids)
                # Nixl:Pull uses QPC slots mapped to physical kv blocks
                # QaicConnector retains the original block-index contract
                prefill_batch_indices = (
                    qaic_prefill_slot_ids
                    if self._kv_connector_name == "NixlConnector"
                    else prefill_block_ids
                )
                hidden_states_prefill = (
                    self.create_logits_np(len(prefill_cum_sum), self.model.vocab_size)
                    if not self.is_kv_consumer and not self.model.include_sampler
                    else None
                )
                # Per-prefill-request total prompt length, for CCL bucket selection.
                num_prompt_tokens_prefill = self.input_batch.num_prompt_tokens[
                    self.num_decodes : self.input_batch.num_reqs
                ]
                # DFlash: bind per-chunk TLM hidden-state buffers for the DLM.
                # Match the QPC's exported feature width, which may differ
                # from the target model's configured hidden size.
                # Reuse the cached buffers (grown on demand) instead of
                # reallocating them each prefill; the proposer drains and copies
                # them out every step before the next prefill, so reuse is safe.
                tlm_prefill_hidden_chunks = None
                if _dflash_prefill:
                    _n_chunks = self.model.num_prefill_chunks(prefill_cum_sum)
                    _hidden_size = self.model.tlm_hidden_size
                    _pfl = self.model.prefill_seq_len
                    # Must match the QPC's hidden_states binding dtype (float16 for
                    # mxfp6/mxint8 models) or setData rejects the buffer.
                    _hs_dtype = self._dflash_hidden_dtype
                    while len(self._tlm_prefill_hidden_chunks) < _n_chunks:
                        self._tlm_prefill_hidden_chunks.append(
                            np.zeros((1, _pfl, _hidden_size), dtype=_hs_dtype)
                        )
                    tlm_prefill_hidden_chunks = self._tlm_prefill_hidden_chunks
                prefill_req_ids = self.input_batch.req_ids[self.num_decodes : num_reqs]
                prefill_reservation_ids = (
                    prefill_block_table
                    if prefill_block_table is not None
                    else prefill_block_ids
                )
                self._reserve_prefill_bank(prefill_reservation_ids, prefill_req_ids)
                pending_prefill_exec_queue = self.model(
                    input_ids=prefill_input_ids,
                    positions=prefill_positions,
                    batch_indices=prefill_batch_indices,
                    is_prompt=True,
                    prefill_cum_sum=prefill_cum_sum,
                    mm_kwargs_list=mm_kwargs_list,
                    prefill_is_partial=prefill_is_partial,
                    logits=hidden_states_prefill,
                    kv_caches=self.kv_caches,
                    callback=callback,
                    block_table=prefill_block_table,
                    slot_id=prefill_slot_ids,
                    lora_ids=prefill_lora_ids,
                    num_prompt_tokens_prefill=num_prompt_tokens_prefill,
                    tlm_prefill_hidden_chunks=tlm_prefill_hidden_chunks,
                    sampling_params=sampling_params_prefill,
                    prefill_output_offset=self.num_decodes,
                    penalty_token_ids=penalty_token_ids,
                )
                if _dflash_prefill:
                    # Prefill is sync for DFlash; per-chunk hidden buffers are
                    # now filled.
                    prefill_req_ids = self.input_batch.req_ids[
                        self.num_decodes : self.input_batch.num_reqs
                    ]
                    assert self.drafter is not None
                    assert tlm_prefill_hidden_chunks is not None
                    self.drafter.build_prefill_pending(
                        prefill_cum_sum,
                        prefill_positions[0]
                        if self.model.uses_mrope
                        else prefill_positions,
                        prefill_block_ids,
                        prefill_is_partial,
                        hidden_states_prefill,
                        tlm_prefill_hidden_chunks,
                        prefill_req_ids,
                    )

            if decode_input_ids.size > 0:
                hidden_states_decode = (
                    None
                    if self.model.include_sampler
                    else self.create_logits_np(
                        self.model.decode_bsz, self.model.vocab_size, self.active_k + 1
                    )
                )
                self.model(
                    input_ids=decode_input_ids,
                    positions=decode_positions,
                    batch_indices=decode_block_ids,
                    is_prompt=False,
                    logits=hidden_states_decode,
                    callback=callback,
                    block_table=decode_block_table,
                    slot_id=decode_slot_ids,
                    lora_ids=decode_lora_ids,
                    dflash_decode_hidden_buf=getattr(self, "_tlm_hidden_buf", None),
                    sampling_params=sampling_params_decode,
                )
            self._kv_publish_after_forward(scheduler_output)
        # mark the current request as finished with PrefillBank so that it's slots are
        # freed out of scheduler loop
        if self.prefill_bank is not None and kv_connector_output is not None:
            self._merge_pending_finished_sending(kv_connector_output)
            self.prefill_bank.mark_finished(kv_connector_output.finished_sending or ())
        hidden_states, logits = None, None
        num_decodes_executed = (
            self.num_decodes if not self.is_kv_consumer else len(self.cu_num_tokens)
        )

        if not self.use_async_scheduling:
            if self.model.include_sampler:
                # Dummy logits and hidden states for bookkeeping
                logits = torch.zeros(
                    (self.input_batch.num_reqs, 1), dtype=torch.float32
                )
                hidden_states = logits
            else:
                hidden_states, logits = self._compute_hidden_states_and_logits(
                    hidden_states_decode,
                    hidden_states_prefill,
                    num_decodes_executed,
                    spec_decode_metadata=spec_decode_metadata,
                )

        spec_decode_common_attn_metadata = None
        if self.speculative_config is not None:
            spec_decode_common_attn_metadata = QaicSpecDecodeCommonAttnMetadata(
                max_seq_len=self.spec_decode_max_seq_len
            )
        if self.is_pooling_model and not self.model_config.is_multimodal_model:
            if not self.use_async_scheduling:
                return self._pool(
                    pending_prefill_exec_queue,
                    num_scheduled_tokens,
                    num_scheduled_tokens_np,
                    kv_connector_output,
                )
            else:
                assert pending_prefill_exec_queue is not None
                async_output = QaicAsyncPoolingModelRunnerOutput(
                    model_runner=self,
                    pending_prefill_exec_queue=pending_prefill_exec_queue,
                    num_scheduled_tokens=num_scheduled_tokens,
                    num_scheduled_tokens_np=num_scheduled_tokens_np,
                    kv_connector_output=kv_connector_output,
                )
                self._pending_output = async_output
                return async_output

        self.execute_model_state = QaicExecuteModelState(
            scheduler_output,
            logits,
            spec_decode_metadata,
            spec_decode_common_attn_metadata,
            hidden_states,
            None,  # sample_hidden_states
            None,  # aux_hidden_states
            None,  # ec_connector_output
            None,  # cudagraph_stats
            None,  # slot_mappings
            hidden_states_decode,
            hidden_states_prefill,
            pending_prefill_exec_queue,
            num_decodes_executed,
            discard_request_mask_np,
            ods_next_token,  # ODS next token.
        )
        self.kv_connector_output = kv_connector_output
        return None

    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors:
        kv_connector_output = self.kv_connector_output
        self.kv_connector_output = None

        if self.execute_model_state is None:
            # Nothing to do (PP non-final rank case), output isn't used.
            if not kv_connector_output:
                return None  # type: ignore[return-value]

            # In case of PP with kv transfer, we need to pass through the
            # kv_connector_output
            if kv_connector_output.is_empty():
                return EMPTY_MODEL_RUNNER_OUTPUT

            output = copy(EMPTY_MODEL_RUNNER_OUTPUT)
            output.kv_connector_output = kv_connector_output
            return output

        if self.use_async_scheduling:
            state = self.execute_model_state

            _connector_metadata = None
            _input_batch_req_ids = None
            _input_batch_req_id_to_index = None
            if self.is_async_kv_producer:
                if has_kv_transfer_group():
                    kv_connector = get_kv_transfer_group()
                    _connector_metadata = deepcopy(
                        kv_connector._get_connector_metadata()
                    )
                    kv_connector.clear_connector_metadata()
                state = self.execute_model_state
                _input_batch_req_ids = self.input_batch.req_ids.copy()
                _input_batch_req_id_to_index = self.input_batch.req_id_to_index.copy()
                # Disagg prefill: unblock the next batch early since sampled
                # tokens are not needed.
                self.execute_model_state = None

            async_output = QaicAsyncGPUModelRunnerOutput(
                model_runner=self,
                state=state,
                grammar_output=grammar_output,
                kv_connector_output=kv_connector_output,
                kv_connector_metadata=_connector_metadata,
                input_batch_req_ids=_input_batch_req_ids,
                input_batch_req_id_to_index=_input_batch_req_id_to_index,
            )
            if not self.is_async_kv_producer:
                self._pending_output = async_output
            return async_output

        # Unpack ephemeral state.
        (
            scheduler_output,
            logits,
            spec_decode_metadata,
            spec_decode_common_attn_metadata,
            hidden_states,
            sample_hidden_states,
            aux_hidden_states,
            ec_connector_output,
            cudagraph_stats,
            slot_mappings,
            *_,
            ods_next_token,
        ) = self.execute_model_state
        # Clear ephemeral state.
        self.execute_model_state = None

        # Apply structured output bitmasks if present.
        if grammar_output is not None:
            if self.model.include_sampler:
                raise ValueError(
                    "Guided decoding is not supported with on-device sampling; "
                    "grammar_output must be None"
                )
            apply_grammar_bitmask(
                scheduler_output,
                self._unpad_grammar_output(scheduler_output, grammar_output),
                self.input_batch,
                logits,
            )

        if self.is_kv_producer:
            sampler_output = self._make_sampler_output(
                torch.zeros((len(self.batch_indices), 1), dtype=torch.int64)
            )
        else:
            if self.model.include_sampler:
                self.input_batch.update_async_output_token_ids()
                sampler_output = self.model.sample(
                    logits,
                    self.input_batch.sampling_metadata,
                    ods_next_token,
                )
            else:
                sampler_output = self._sample(logits, spec_decode_metadata)

        # AOT-only path: eager mode returns early via super().execute_model() above.
        self._draft_token_ids = None
        self._draft_token_req_ids = None
        self.input_batch.prev_sampled_token_ids = None

        def propose_draft_token_ids(sampled_token_ids):
            self._draft_token_ids = self.propose_draft_token_ids(
                scheduler_output,
                sampled_token_ids,
                self.input_batch.sampling_metadata,
                hidden_states,
                sample_hidden_states,
                aux_hidden_states,
                spec_decode_metadata,
                spec_decode_common_attn_metadata,  # type: ignore[arg-type]
                slot_mappings,
            )
            self._copy_draft_token_ids_to_cpu(scheduler_output)

        # This block mirrors GPUModelRunner (gpu_model_runner.py:3640).
        # Difference: spec_decode_common_attn_metadata uses
        # QaicSpecDecodeCommonAttnMetadata (minimal stub with .max_seq_len only)
        # instead of CommonAttentionMetadata.
        spec_config = self.speculative_config
        propose_drafts_after_bookkeeping = False
        if spec_config is not None and not self.is_kv_producer:
            # DFlash writes a bonus-token slot in addition to the K drafts.
            draft_positions = self.num_spec_tokens + int(spec_config.use_dflash())
            input_fits_in_drafter = spec_decode_common_attn_metadata is not None and (
                spec_decode_common_attn_metadata.max_seq_len + draft_positions
                <= self.effective_drafter_max_model_len
            )
            # QAIC: draft_model always proposes after bookkeeping because
            # QAICInferenceSession.run() is fully synchronous and we need CPU
            # token IDs.
            propose_drafts_after_bookkeeping = input_fits_in_drafter

        (
            num_nans_in_logits,
            _num_nans_device,
            logprobs_lists,
            valid_sampled_token_ids,
            prompt_logprobs_dict,
            req_ids_output_copy,
            req_id_to_index_output_copy,
            invalid_req_indices,
        ) = self._bookkeeping_sync(
            scheduler_output,
            sampler_output,
            logits,
            hidden_states,
            scheduler_output.total_num_scheduled_tokens,
        )
        if self.model.include_sampler:
            num_nans_in_logits = None

        if getattr(self.model, "dflash_hybrid", False):
            # Acceptance is now known: stage the inputs to commit during the
            # next verification call, without running the target a second time.
            self.model.queue_dflash_prefix(valid_sampled_token_ids[: self.num_decodes])

        # DFlash: advance DLM KV cache for prefilled requests every step, even when
        # decode drafting is skipped (e.g. sequence too long for the drafter).
        if (
            self.speculative_config is not None
            and self.speculative_config.use_dflash()
            and not self.is_kv_producer
            and self.drafter is not None
        ):
            self.drafter.update_prefill_kv()
            if not propose_drafts_after_bookkeeping:
                # Keep shorter requests' DLM KV current; out-of-context rows skip.
                self.drafter.propose(
                    self.input_batch,
                    valid_sampled_token_ids,
                    self.batch_indices,
                    self._tlm_hidden_buf,
                    commit=False,
                )

        if propose_drafts_after_bookkeeping:
            # ngram and other speculative decoding methods use the sampled
            # tokens on the CPU, so they are run after bookkeeping.
            propose_draft_token_ids(valid_sampled_token_ids)

        return ModelRunnerOutput(
            req_ids=req_ids_output_copy,
            req_id_to_index=req_id_to_index_output_copy,
            sampled_token_ids=valid_sampled_token_ids,
            logprobs=logprobs_lists,
            prompt_logprobs_dict=prompt_logprobs_dict,
            pooler_output=[],
            kv_connector_output=kv_connector_output,
            num_nans_in_logits=num_nans_in_logits,
        )

    def _make_sampler_output(
        self,
        next_token_ids: torch.Tensor,
    ) -> SamplerOutput:
        return SamplerOutput(next_token_ids, None)

    def propose_draft_token_ids(
        self,
        scheduler_output: SchedulerOutput,
        sampled_token_ids: torch.Tensor | list[list[int]],
        sampling_metadata: SamplingMetadata,
        hidden_states: torch.Tensor,
        sample_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        spec_decode_metadata: SpecDecodeMetadata | None,
        common_attn_metadata: QaicSpecDecodeCommonAttnMetadata,
        slot_mappings: dict[str, torch.Tensor] | list[dict[str, torch.Tensor]] | None,
    ) -> list[list[int]] | torch.Tensor:
        spec_config = self.speculative_config
        assert spec_config is not None
        assert self.drafter is not None
        # QPCs are compiled for a fixed K (the platform rejects dynamic SD).
        num_spec_tokens = spec_config.num_speculative_tokens
        if spec_config.method == "ngram":
            draft_token_ids = self.drafter.propose(  # type: ignore[call-arg]
                num_spec_tokens,
                sampled_token_ids,
                self.input_batch.num_tokens_no_spec,
                self.input_batch.token_ids_cpu,
                slot_mappings=slot_mappings,
            )
        elif spec_config.method == "suffix":
            # convert input_ids from int64 -> int32 to satisfy
            # ArcticInference type checks
            token_ids_cpu_orig = self.input_batch.token_ids_cpu
            self.input_batch.token_ids_cpu = token_ids_cpu_orig.astype(
                np.int32, copy=False
            )
            draft_token_ids = self.drafter.propose(  # type: ignore[call-arg]
                num_spec_tokens,
                self.input_batch,
                sampled_token_ids,
                slot_mappings=slot_mappings,
            )
            self.input_batch.token_ids_cpu = token_ids_cpu_orig
        elif spec_config.uses_draft_model():
            draft_token_ids = self.drafter.propose(
                sampled_token_ids,
                scheduler_output,
                self.input_batch,
                self.batch_indices,
            )
        elif spec_config.use_dflash():
            # DLM prefill KV was already advanced this step by update_prefill_kv();
            # propose encapsulates the DFlash decode-drafting logic.
            draft_token_ids = self.drafter.propose(
                self.input_batch,
                sampled_token_ids,
                self.batch_indices,
                self._tlm_hidden_buf,
            )
        else:
            raise ValueError(
                f"Unknown speculative decoding method: {spec_config.method}"
            )
        return draft_token_ids

    def _setup_dflash_hidden_capture(self) -> None:
        """Allocate + bind the TLM decode hidden-state buffer for DFlash. The DLM
        proposer reads self._tlm_hidden_buf each decode step; _run_decode captures
        the TLM decode hidden states into it via the bound output."""
        # Public num_speculative_tokens is block_size - 1, so block_size = K + 1.
        block_size = self.speculative_config.num_speculative_tokens + 1
        hidden_size = self.model.tlm_hidden_size
        decode_bsz = self.model.decode_bsz
        hidden_info = self.model.get_io_shape_and_dtype(
            self.model.tlm_hidden_states_name, is_input=False
        )
        if hidden_info is None:
            raise ValueError("DFlash target QPC is missing projected hidden states.")
        _, self._dflash_hidden_dtype, _ = hidden_info
        assert self.drafter is not None
        if hidden_size != self.drafter.hidden_size:
            raise ValueError("DFlash target/draft feature widths must match.")
        self._tlm_hidden_buf = np.zeros(
            (decode_bsz, block_size, hidden_size), dtype=self._dflash_hidden_dtype
        )
        # Reusable per-chunk TLM prefill hidden-state buffers, grown on demand
        # in the prefill path (see execute loop) to avoid reallocating each step.
        self._tlm_prefill_hidden_chunks: list[np.ndarray] = []

    def load_model(self, *args, **kwargs) -> None:
        logger.info("Starting to load model %s...", self.model_config.model)
        time_before_load = time.perf_counter()
        from vllm_qaic.model_loader.qaic import load_qaic_model

        _has_draft_model = (
            self.speculative_config is not None
            and self.speculative_config.uses_draft_model()
            and self.drafter is not None
        )
        with set_current_vllm_config(self.vllm_config):
            speculative_model_type = "default"
            if self.num_spec_tokens:
                speculative_model_type = "target"
            # When a draft model is present, defer the compile-only early
            # exit until the drafter has also compiled (see
            # QaicDraftModelProposer.load_model() below) -- otherwise the
            # process exits after the target compiles and the draft's QPC
            # never gets built.
            self.model: nn.Module = load_qaic_model(
                self.vllm_config,
                speculative_model_type,
                raise_on_compile_complete=not _has_draft_model,
            )
            # Sync decode_ks from the loaded model: _decode_ks_from_session()
            # corrects it to the QPC's actual specializations (e.g. [0] for a
            # seq_len=1-only QPC, or [0, K] for a multi-spec QPC).  Without this
            # sync the runner may hold stale init-time values that differ from
            # what the model's _run_decode buffers support.
            self.decode_ks = list(self.model.decode_ks)  # type: ignore[arg-type]
            self.active_k = self.decode_ks[-1]
            # FIXME load_lora_model parameters have changed in the mixin
            if self.lora_config:
                self.model = self.load_lora_model(
                    self.model,
                    self.vllm_config,
                    self.device,
                )
        self.kv_cache_info = (
            self.model.kv_cache_info if self.model.disagg_serving_en else None
        )
        self.native_kv_cache_info = (
            self.model.native_kv_cache_info if self.model.disagg_serving_en else None
        )
        kv_transfer_config = self.vllm_config.kv_transfer_config
        if (
            self.kv_cache_info
            and kv_transfer_config is not None
            and kv_transfer_config.kv_connector == "QaicLMCacheConnectorV1"
        ):
            assert len(set(self.kv_cache_info)) == 1, (
                "QaicLMCacheConnectorV1 currently does not support"
                " models with hybrid KV cache"
            )
        if _has_draft_model and self.drafter is not None:
            self.drafter.load_model()
        elif (
            self.speculative_config is not None
            and self.speculative_config.use_dflash()
            and self.drafter is not None
        ):
            # DFlash: the DLM's sub-block fan-out is sized by the TLM prefill_seq_len.
            self.drafter.tlm_prefill_seq_len = self.model.prefill_seq_len
            self.drafter.load_model()
            self._setup_dflash_hidden_capture()

        time_after_load = time.perf_counter()
        logger.info(
            "Model loading took %.6f seconds",
            time_after_load - time_before_load,
        )

    def _qaic_warm_up_drafter(self) -> None:
        # Runs outside _qaic_dummy_run so disagg decode nodes (which return
        # early there) still compile the ngram kernel at start-up.
        from vllm_qaic.spec_decode.ngram_warmup import (  # noqa: PLC0415
            maybe_warm_up_ngram_proposer,
        )

        # The parent only sets self.drafter when speculative decoding is on.
        maybe_warm_up_ngram_proposer(
            self.speculative_config,
            getattr(self, "drafter", None),
            self.input_batch,
        )

    def kv_connector_no_forward(
        self,
        scheduler_output: SchedulerOutput,
        vllm_config: VllmConfig,
    ) -> ModelRunnerOutput:
        """Connector-only step without a forward pass.

        Overrides the mixin version so the NIXL-Pull prefill bank is honored.
        """
        with (
            set_forward_context(None, vllm_config),
            self.maybe_get_kv_connector_output(
                scheduler_output, wait_for_save=False
            ) as kv_connector_output,
        ):
            pass

        if self.prefill_bank is not None and kv_connector_output is not None:
            self._merge_pending_finished_sending(kv_connector_output)
            self.prefill_bank.mark_finished(kv_connector_output.finished_sending or ())

        return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

    def _use_torch_view_kv_connector(self) -> bool:
        return self._kv_connector_name in (
            "NixlConnector",
            "NixlPullConnector",
            "NixlPushConnector",
            "MooncakeConnector",
            "MooncakeStoreConnector",
        )

    def _use_prefill_bank(self) -> bool:
        return self._kv_connector_name == "NixlConnector" and self.is_kv_producer

    @staticmethod
    def _parse_kv_layer_idx(layer_name: str) -> int:
        if layer_name.startswith("layer_"):
            return int(layer_name.split("_", 1)[1])
        for part in layer_name.replace(".", "_").split("_"):
            if part.isdigit():
                return int(part)
        raise ValueError(f"cannot parse KV layer index from {layer_name!r}")

    @staticmethod
    def _qpc_attention_kv_idx(name: str) -> int | None:
        if name.startswith("past_key"):
            return 0
        if name.startswith("past_value"):
            return 1
        return None

    def _collect_qpc_kv_binding_info(
        self,
    ) -> tuple[
        list[tuple[str, int]],
        dict[str, tuple[int, int]],
        dict[str, tuple[int, ...]],
        torch.dtype | None,
    ]:
        decode_buffer_map = self.model.session.decode_buff_map
        binding_info: dict[str, tuple[int, int]] = {}
        qpc_shapes: dict[str, tuple[int, ...]] = {}
        torch_dtype: torch.dtype | None = None

        for name, _ in decode_buffer_map:
            kv_idx = self._qpc_attention_kv_idx(name)
            shape, np_dtype, _ = self.model.get_io_shape_and_dtype(name)
            qpc_shape = tuple(shape)
            if len(qpc_shape) != 4:
                raise NotImplementedError(
                    "QAIC NIXL/Mooncake does not support rank-3 KV caches"
                )
            if kv_idx is None:
                raise NotImplementedError(f"Unexpected QPC KV buffer: {name}")
            if torch_dtype is None:
                torch_dtype = torch.from_numpy(np.empty(0, dtype=np_dtype)).dtype
            layer_idx = self._parse_kv_layer_idx(name)
            binding_info[name] = (layer_idx, kv_idx)
            qpc_shapes[name] = qpc_shape
        return decode_buffer_map, binding_info, qpc_shapes, torch_dtype

    def _build_paged_torch_view_kv_caches(
        self,
        kv_cache_config: KVCacheConfig,
        decode_buff_map: list[tuple[str, int]],
        binding_info: dict[str, tuple[int, int]],
        qpc_shapes: dict[str, tuple[int, ...]],
        torch_dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Return the connector-facing KV tensors, keyed by vLLM layer name.

        Connector side: one block-major tensor per layer, (num_blocks, 2, heads,
        block, dim), so K and V of a block are adjacent.
        QPC side: one contiguous plane per K/V buffer. _kv_staging_copy moves
        data between the two.
        """
        num_blocks = int(kv_cache_config.num_blocks)  # includes null block 0

        # QPC side, in binding order.
        self._paged_kv_cache_buffers = [
            torch.zeros(qpc_shapes[name], dtype=torch_dtype).numpy()
            for name, _ in decode_buff_map
        ]
        self._qpc_plane_layout = [binding_info[name] for name, _ in decode_buff_map]

        # Connector side: one tensor per layer index.
        self._canon_by_idx = {}
        for name, (layer_idx, _) in binding_info.items():
            if layer_idx not in self._canon_by_idx:
                page_shape = qpc_shapes[name][1:]
                self._canon_by_idx[layer_idx] = torch.zeros(
                    (num_blocks, 2, *page_shape), dtype=torch_dtype
                )

        # Connector registration is keyed by vLLM layer name.
        kv_cache_layers: dict[str, torch.Tensor] = {}
        for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
            for layer_name in kv_cache_tensor.layers:
                layer_idx = self._parse_kv_layer_idx(layer_name)
                if layer_idx in self._canon_by_idx:
                    kv_cache_layers[layer_name] = self._canon_by_idx[layer_idx]

        # Every physical block id refers to the same QPC buffer list.
        self.kv_caches = [self._paged_kv_cache_buffers] * num_blocks
        self.prefill_bank = (
            QaicPrefillBank(2 * num_blocks + 1) if self._use_prefill_bank() else None
        )
        return kv_cache_layers

    def _build_torch_view_kv_caches(
        self,
        kv_cache_config: KVCacheConfig,
    ) -> dict[str, torch.Tensor]:
        if not getattr(self.model, "paged_attention", False):
            raise RuntimeError(
                "QAIC NIXL/Mooncake torch-view KV registration requires paged "
                "attention. Non-paged KV registration is intentionally unsupported."
            )
        decode_buff_map, binding_info, qpc_shapes, torch_dtype = (
            self._collect_qpc_kv_binding_info()
        )
        return self._build_paged_torch_view_kv_caches(
            kv_cache_config, decode_buff_map, binding_info, qpc_shapes, torch_dtype
        )

    def _kv_staging_copy(self, vids: np.ndarray | None, to_canonical: bool) -> None:
        """Copy vLLM block ids between QPC planes and canonical tensors.

        vLLM block id ``v`` is canonical row ``v``; the QPC row is ``v - 1``
        (the null block 0 is not in the QPC, matching ``block_table - 1``).
        """
        if not self._canon_by_idx or vids is None or vids.size == 0:
            return
        vid_t = torch.from_numpy(np.asarray(vids, dtype=np.int64))
        row_t = vid_t - 1
        for plane, (layer_idx, kv_idx) in zip(
            self._paged_kv_cache_buffers, self._qpc_plane_layout, strict=True
        ):
            canon = self._canon_by_idx.get(layer_idx)
            if canon is None:
                continue
            qpc = torch.from_numpy(plane)
            if to_canonical:
                canon[vid_t, kv_idx] = qpc[row_t]
            else:
                qpc[row_t] = canon[vid_t, kv_idx]

    def _kv_publish_vids(self, scheduler_output: SchedulerOutput) -> np.ndarray:
        """Block ids written by this step (blocks covering the newly computed tokens)."""
        bs = self.cache_config.block_size
        block_table = self.input_batch.block_table[0].get_numpy_array()
        chunks = []
        for req_id, n in scheduler_output.num_scheduled_tokens.items():
            idx = self.input_batch.req_id_to_index.get(req_id)
            if idx is None or n <= 0:
                continue
            start = int(self.input_batch.num_computed_tokens_cpu[idx])
            chunks.append(block_table[idx, start // bs : (start + n - 1) // bs + 1])
        if not chunks:
            return np.empty(0, dtype=np.int64)
        vids = np.concatenate(chunks)
        return np.unique(vids[vids > 0]).astype(np.int64)

    def _kv_fetch_vids(self, scheduler_output: SchedulerOutput) -> np.ndarray:
        """Block ids of newly scheduled requests that already have computed tokens.

        These blocks were loaded by the connector (remote KV) or are local
        prefix-cache hits; in both cases the canonical copy is current.
        """
        bs = self.cache_config.block_size
        ids: list[int] = []
        for new_req in scheduler_output.scheduled_new_reqs:
            nct = int(new_req.num_computed_tokens)
            if nct <= 0 or not new_req.block_ids:
                continue
            ids.extend(new_req.block_ids[0][: -(-nct // bs)])
        vids = np.asarray(ids, dtype=np.int64)
        return np.unique(vids[vids > 0])

    def _kv_publish_after_forward(self, scheduler_output: SchedulerOutput) -> None:
        if not self._canon_by_idx:
            return
        vids = self._kv_publish_vids(scheduler_output)
        if self.use_async_scheduling:
            # QPC completion is deferred; publish in complete_all_inf().
            self._kv_publish_pending_vids = vids
        else:
            # Sync mode: the QPC calls above have already completed.
            self._kv_staging_copy(vids, to_canonical=True)

    def _reserve_prefill_bank(self, block_ids: np.ndarray, req_ids: list[str]) -> None:
        if not self._use_prefill_bank() or block_ids.size == 0:
            return
        if len(req_ids) != block_ids.shape[0]:
            raise RuntimeError(
                "QAIC prefill bank needs one request id per prefill slot: "
                f"num_req_ids={len(req_ids)}, num_slots={block_ids.shape[0]}"
            )
        if block_ids.ndim == 2:
            for row, req_id in zip(block_ids, req_ids, strict=True):
                physical_blocks = (np.unique(row[row >= 0]) + 1).astype(np.int64)
                if self.prefill_bank is not None:
                    self.prefill_bank.reserve(
                        physical_blocks.tolist(), req_id, self._drain_prefill_bank
                    )
            return

        for physical_block_id, req_id in zip(block_ids, req_ids, strict=True):
            physical_block = int(physical_block_id) + 1
            if self.prefill_bank is not None:
                self.prefill_bank.reserve(
                    [physical_block], req_id, self._drain_prefill_bank
                )

    def _drain_prefill_bank(self) -> None:
        if (
            self.prefill_bank is None
            or not self.is_kv_producer
            or not has_kv_transfer_group()
        ):
            return
        finished_sending, _ = get_kv_transfer_group().get_finished(set())
        if not finished_sending:
            return
        self.prefill_bank.mark_finished(finished_sending)
        self._pending_finished_sending.update(finished_sending)

    def _merge_pending_finished_sending(
        self, kv_connector_output: KVConnectorOutput | None
    ) -> None:
        if kv_connector_output is None or not self._pending_finished_sending:
            return
        if kv_connector_output.finished_sending is None:
            kv_connector_output.finished_sending = set()
        kv_connector_output.finished_sending.update(self._pending_finished_sending)
        self._pending_finished_sending.clear()

    def _qaic_dummy_run(self) -> None:
        if self.is_pooling_model:
            # TODO: check if pooler dummy run can be added
            logger.debug("Skipping dummy run for pooling model")
            return

        if self.model.disagg_serving_en:
            self.model.disagg_dummy_run()
            return
        if self.model.is_vision_encoder:
            return

        is_cohere_asr = self.model.config.model_type == "cohere_asr"
        if is_cohere_asr:
            decoder_start_token_id = self.model.config.decoder_start_token_id
            if decoder_start_token_id is None:
                decoder_start_token_id = self.model.config.bos_token_id

        # Decode (SpD-aware: allocate max_decode_tokens per request)
        decode_bsz = self.model.decode_bsz
        decode_num_tokens = decode_bsz * self.max_decode_tokens
        decode_input_ids = np.array([0] * decode_num_tokens, dtype=np.int64)
        if self.uses_mrope:
            decode_positions = np.zeros((4, decode_num_tokens), dtype=np.int64)
        else:
            decode_positions = np.array([0] * decode_num_tokens, dtype=np.int64)
        if is_cohere_asr:
            decode_input_ids.fill(decoder_start_token_id)
            decode_positions.fill(self.model.prefill_seq_len)
        decode_block_ids = np.arange(decode_bsz, dtype=np.int64)
        if "block_table" in self.model.session.input_names:
            decode_block_table = np.zeros(
                (decode_bsz, self.model.num_gpu_blocks_per_batch), dtype=np.int64
            )
            decode_slot_ids = np.zeros(decode_bsz, dtype=np.int64)
        else:
            decode_block_table, decode_slot_ids = None, None
        decode_lora_ids = None
        if self.lora_config:
            decode_lora_ids = np.arange(decode_bsz, dtype=np.int64)

        decode_mm_kwargs_list = None
        if self.model.is_multimodal_model and self.model.default_mm_kwargs:
            decode_mm_kwargs_list = [self.model.default_mm_kwargs] * decode_bsz

        decode_sampling_params = (
            self._dummy_ods_sampling_params(decode_bsz)
            if self.model.include_sampler
            else None
        )
        decode_logits = self.create_logits_np(
            self.model.decode_bsz, self.model.vocab_size, self.max_decode_tokens
        )
        decode_inputs = dict(
            input_ids=decode_input_ids,
            positions=decode_positions,
            batch_indices=decode_block_ids,
            lora_ids=decode_lora_ids,
            is_prompt=False,
            logits=decode_logits,
            mm_kwargs_list=decode_mm_kwargs_list,
            dflash_decode_hidden_buf=getattr(self, "_tlm_hidden_buf", None),
            sampling_params=decode_sampling_params,
            block_table=decode_block_table,
            slot_id=decode_slot_ids,
        )
        if not is_cohere_asr:
            self.model(**decode_inputs)

        # Prefill
        prefill_bsz = self.model.prefill_bsz
        prefill_seq_len = self.model.prefill_seq_len
        if is_cohere_asr:
            prefill_input_ids = np.full(
                prefill_bsz * prefill_seq_len, decoder_start_token_id, dtype=np.int64
            )
        else:
            prefill_input_ids = self.input_batch.token_ids_cpu[
                :prefill_bsz, :prefill_seq_len
            ].flatten()
        if self.uses_mrope:
            prefill_positions = np.tile(
                self.arange_np[:prefill_seq_len], (4, prefill_bsz, 1)
            )
        else:
            prefill_positions = self.arange_np[:prefill_seq_len].repeat(prefill_bsz)
        prefill_block_ids = np.arange(prefill_bsz)
        prefill_cum_sum = np.array(
            [prefill_seq_len] * prefill_bsz, dtype=np.int64
        ).cumsum()
        if "block_table" in self.model.session.input_names:
            prefill_block_table = np.zeros(
                (prefill_bsz, self.model.num_gpu_blocks_per_batch), dtype=np.int64
            )
            prefill_slot_ids = np.zeros(prefill_bsz, dtype=np.int64)
        else:
            prefill_block_table, prefill_slot_ids = None, None
        prefill_lora_ids = None
        if self.lora_config:
            prefill_lora_ids = np.arange(prefill_bsz, dtype=np.int64)
        mm_kwargs_list = None
        if self.model.is_multimodal_model and self.model.default_mm_kwargs:
            prefill_mm_kwargs = self.model.default_mm_kwargs
            if is_cohere_asr and "input_features" in self.model.mm_input_info:
                # Encoder prefill needs its full binding, not the one-frame
                # decode default. Preserve any valid-length input unchanged.
                shape, dtype = self.model.mm_input_info["input_features"]
                prefill_mm_kwargs = dict(prefill_mm_kwargs)
                prefill_mm_kwargs["input_features"] = np.zeros(shape, dtype=dtype)
            mm_kwargs_list = [prefill_mm_kwargs] * prefill_bsz

        prefill_sampling_params = (
            self._dummy_ods_sampling_params(prefill_bsz)
            if self.model.include_sampler
            else None
        )
        prefill_logits = self.create_logits_np(prefill_bsz, self.model.vocab_size)
        pending_prefill_exec_queue = self.model(
            input_ids=prefill_input_ids,
            positions=prefill_positions,
            batch_indices=prefill_block_ids,
            lora_ids=prefill_lora_ids,
            is_prompt=True,
            prefill_cum_sum=prefill_cum_sum,
            mm_kwargs_list=mm_kwargs_list,
            logits=prefill_logits,
            sampling_params=prefill_sampling_params,
            block_table=prefill_block_table,
            slot_id=prefill_slot_ids,
        )

        if self.use_async_scheduling:
            self.complete_all_inf(
                pending_prefill_exec_queue,
                0 if is_cohere_asr else decode_bsz,
            )
        if is_cohere_asr:
            # Populate retained encoder state before cached decode reads it.
            self.model(**decode_inputs)
            if self.use_async_scheduling:
                self.complete_all_inf(None, decode_bsz)

    def _gather_mm_embeddings(
        self,
        scheduler_output: SchedulerOutput,
        req_ids: list[str] | None = None,
        for_pooling_output: bool = False,
    ) -> list:
        """
        Modified from GPUModelRunner's _gather_mm_embeddings
        Added for_pooling_output argument
        Removed code related to multimodal pruning
        (Efficient Video Sampling (EVS) for redundant video tokens pruning)
        to support that in the future once we support video,
        need to pull in relevant code from vllm's implementation
        for Qwen2.5VL and Qwen3VL.
        """
        mm_embeds: list[torch.Tensor | None] = []

        if req_ids is None:
            req_ids = self.input_batch.req_ids

        for req_id in req_ids:
            mm_embeds_req: list[torch.Tensor] = []

            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            req_state = self.requests[req_id]
            num_computed_tokens = req_state.num_computed_tokens

            for mm_feature in req_state.mm_features:
                pos_info = mm_feature.mm_position
                start_pos = pos_info.offset
                num_encoder_tokens = pos_info.length

                # The encoder output is needed if the two ranges overlap:
                # [num_computed_tokens,
                #  num_computed_tokens + num_scheduled_tokens) and
                # [start_pos, start_pos + num_encoder_tokens)
                if start_pos >= num_computed_tokens + num_scheduled_tokens:
                    # The encoder output is not needed in this step.
                    break
                if start_pos + num_encoder_tokens <= num_computed_tokens:
                    # The encoder output is already processed and stored
                    # in the decoder's KV cache.
                    continue

                start_idx = max(num_computed_tokens - start_pos, 0)
                end_idx = min(
                    num_computed_tokens - start_pos + num_scheduled_tokens,
                    num_encoder_tokens,
                )
                assert start_idx < end_idx
                curr_embeds_start, curr_embeds_end = (
                    pos_info.get_embeds_indices_in_range(start_idx, end_idx)
                )
                # If there are no embeddings in the current range, we skip
                # gathering the embeddings.
                if curr_embeds_start == curr_embeds_end:
                    continue

                mm_hash = mm_feature.identifier
                encoder_output = self.encoder_cache.get(mm_hash, None)
                assert encoder_output is not None, f"Encoder cache miss for {mm_hash}."

                if pos_info.is_embed is not None:
                    mm_embeds_item = encoder_output[curr_embeds_start:curr_embeds_end]
                else:
                    mm_embeds_item = encoder_output[start_idx:end_idx]

                mm_embeds_req.append(mm_embeds_item)

            if len(mm_embeds_req) == 0:
                mm_embeds.append(None)
            elif len(mm_embeds_req) == 1:
                item = mm_embeds_req[0]
                mm_embeds.append(item.unsqueeze(0) if item.ndim == 2 else item)
            else:
                # Multi-image support is currently limited to Qwen2.5-VL, Qwen3-VL,
                # and InternVL. Compatibility with video inputs and
                # other models is untested and may not work as expected.
                if for_pooling_output and not self.model.is_qwenvl:
                    mm_embeds.append(torch.stack(mm_embeds_req, dim=0))
                else:
                    mm_embeds.append(torch.cat(mm_embeds_req, dim=-2))
        return mm_embeds

    def _update_states(self, scheduler_output: SchedulerOutput) -> None:
        # Capture the mm_hashes the scheduler is freeing this step BEFORE the
        # base implementation pops them from self.encoder_cache. The base pop
        # drops the torch view over the SHM buffer; only AFTER that is it safe
        # to unlink the SHM segment (else use-after-free on the torch tensor).
        freed_mm_hashes = list(scheduler_output.free_encoder_mm_hashes)
        super()._update_states(scheduler_output)
        if freed_mm_hashes and has_ec_transfer() and not get_ec_transfer().is_producer:
            get_ec_transfer().free_caches(freed_mm_hashes)

    def make_encoder_model_runner_output(
        self,
        mm_embeds: list[torch.Tensor],
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        num_reqs = self.input_batch.num_reqs
        assert num_reqs == len(self.input_batch.pooling_params), (
            "Either all or none of the requests in a batch must be pooling request"
        )
        mm_embeds = mm_embeds[:num_reqs]

        model_runner_output = ModelRunnerOutput(
            req_ids=self.input_batch.req_ids.copy(),
            req_id_to_index=self.input_batch.req_id_to_index.copy(),
        )

        if (
            mm_embeds is not None
            and has_ec_transfer()
            and get_ec_transfer().is_producer
        ):
            mm_embeds = [
                torch.zeros((1,) * t.ndim, dtype=t.dtype, device=t.device)
                for t in mm_embeds
            ]
        model_runner_output.pooler_output = mm_embeds

        return model_runner_output

    def get_model(self) -> nn.Module:
        return self.model

    def get_supported_generation_tasks(self) -> list[GenerationTask]:
        supported_tasks = list[GenerationTask]()
        if self.model.config.model_type in ("whisper", "cohere_asr"):
            supported_tasks.append("transcription")
        else:
            supported_tasks.append("generate")
        return supported_tasks

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks = list[SupportedTask]()

        if self.model_config.runner_type == "generate":
            tasks.extend(self.get_supported_generation_tasks())
        if self.model_config.runner_type == "pooling":
            tasks.extend(self.model.pooler.get_supported_tasks())

        return tuple(tasks)

    def _uses_torch_view_kv_connector(self) -> bool:
        return self._kv_connector_name in (
            "NixlConnector",
            "MooncakeConnector",
            "NixlPushConnector",
        )

    def _uses_prefill_bank(self) -> bool:
        # Only producers need to wait for remote KV sends before reusing blocks
        # for Nixl:PULL mode.
        return self._kv_connector_name == "NixlConnector" and self.is_kv_producer

    @staticmethod
    def _parse_kv_layer_idx(layer_name: str) -> int:
        for part in layer_name.replace(".", "_").split("_"):
            if part.isdigit():
                return int(part)
        raise ValueError(f"Unable to parse KV layer index from {layer_name}")

    def _collect_qpc_kv_binding_info(
        self,
    ) -> tuple[list[tuple[int, int, tuple[int, ...], int]], torch.dtype | None]:
        decode_buff_map = self.model.session.decode_buff_map
        view_specs = []
        torch_dtype: torch.dtype | None = None
        for name, _ in decode_buff_map:
            layer_idx = self._parse_kv_layer_idx(name)

            if not name.startswith(("past_key", "past_value")):
                raise NotImplementedError(
                    "QAIC KV views currently support FullAttentionSpec only: "
                    f"unsupported binding {name}"
                )
            shape, np_dtype, _ = self.model.get_io_shape_and_dtype(name)
            qpc_shape = tuple(shape)
            if torch_dtype is None:
                torch_dtype = torch.from_numpy(np.empty(0, dtype=np_dtype)).dtype

            kv_idx = 0 if name.startswith("past_key") else 1
            view_specs.append(
                (layer_idx, kv_idx, qpc_shape, int(np.prod(qpc_shape[1:])))
            )
        return view_specs, torch_dtype

    def _build_torch_view_kv_caches(
        self,
        kv_cache_config: KVCacheConfig,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        num_blocks = int(kv_cache_config.num_blocks)
        if num_blocks <= 1:
            raise RuntimeError(
                "QAIC NIXL KV cache needs at least one null block and one data block."
            )

        view_specs, torch_dtype = self._collect_qpc_kv_binding_info()

        dtype_size = (
            torch.tensor([], dtype=torch_dtype).element_size()
            if torch_dtype is not None
            else None
        )
        layer_tensors: dict[int, torch.Tensor] = {}
        kv_cache_layers: dict[str, torch.Tensor | list[torch.Tensor]] = {}

        for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
            if dtype_size is None:
                continue
            flat_kv_payload = kv_cache_tensor.size // dtype_size // num_blocks // 2

            # vLLM 0.30 represents the layer covered by a KV cache
            # allocation in layers. Older KVCacheTensor used "shared_by"
            # for this field
            layer_names = kv_cache_tensor.layers

            for layer_name in layer_names:
                # layer_name : layers.{integer}; the dotted numeric
                # component is required by connectors that extract layer IDs.
                layer_idx = self._parse_kv_layer_idx(layer_name)
                layer_tensors.setdefault(
                    layer_idx,
                    torch.empty((2, num_blocks, flat_kv_payload), dtype=torch_dtype),
                )
                # The QAIC execution view is indexed as [KV, block, ...],
                # # while NIXL interprets dimension 0 as the block dimension.
                # Register a transposed view with NIXL without changing the
                # QAIC-facing tensor used below.
                kv_cache_layers[layer_name] = layer_tensors[layer_idx].transpose(0, 1)

        if not layer_tensors:
            raise RuntimeError("No KV cache layers found for NIXL registration.")

        self.kv_caches = [[] for _ in range(self.scheduler_config.max_num_seqs)]
        self._kv_caches_by_physical_block = [[] for _ in range(num_blocks)]
        for physical_block in range(num_blocks):
            self._kv_caches_by_physical_block[physical_block] = [
                layer_tensors[layer_idx][kv_idx, physical_block, :qpc_payload]
                .reshape((1, *qpc_shape[1:]))
                .numpy()
                for layer_idx, kv_idx, qpc_shape, qpc_payload in view_specs
            ]

        for qpc_slot in range(self.scheduler_config.max_num_seqs):
            physical_block = qpc_slot + 1
            if physical_block >= num_blocks:
                raise RuntimeError(
                    "Not enough vLLM KV blocks to map QAIC slot to non-null block: "
                    f"qpc_slot={qpc_slot}, num_blocks={num_blocks}"
                )
            self.kv_caches[qpc_slot] = self._kv_caches_by_physical_block[physical_block]

        self.prefill_bank = (
            QaicPrefillBank(2 * num_blocks) if self._uses_prefill_bank() else None
        )

        return kv_cache_layers

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Initialize KV cache based on `kv_cache_config`.
        Args:
            kv_cache_config: Configuration for the KV cache, including the KV
            cache size of each layer
        """
        self.kv_cache_config = kv_cache_config
        if has_kv_transfer_group():
            if self._use_torch_view_kv_connector():
                # use torch view kv cache as we are using Nixl/Mooncake
                self.kv_cache_layers = self._build_torch_view_kv_caches(kv_cache_config)
                get_kv_transfer_group().register_kv_caches(self.kv_cache_layers)
            else:
                # The transfer mailbox is indexed by physical KV block id - 1
                # (see connector.start_load_kv), so it must cover the whole block
                # pool, not just max_num_seqs. Resize it in place: the connector
                # keeps a reference to this list.
                self.kv_caches[:] = [[] for _ in range(kv_cache_config.num_blocks)]

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """
        Generates the KVCacheSpec by parsing the kv cache format from each
        Attention module in the static forward context.
        Returns:
            KVCacheSpec: A dictionary mapping layer names to their KV cache
            format. Layers that do not need KV cache are not included.
        """
        block_size = self.cache_config.block_size
        kv_cache_spec: dict[str, KVCacheSpec] = {}
        n_layers = self.model_config.get_num_layers(self.parallel_config)
        for i in range(n_layers):
            # Keep the numeric index as a distinct dotted component. Some
            # KV connectors (e.g. Mooncake) parse indices from module-style
            # names and reject underscores in ``layer_0``.
            layer_name = f"layers.{i}"
            kv_cache_spec[layer_name] = FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_size,
                dtype=self.kv_cache_dtype,
            )
        return kv_cache_spec

    def add_lora(self, lora_request: LoRARequest) -> bool:
        if not self.lora_manager:
            raise RuntimeError("LoRA is not enabled.")
        return True

    @staticmethod
    def _save_kv_and_finalize_connector_output(
        kv_connector: KVConnectorBase,
        output: KVConnectorOutput,
        finished_req_ids,
        wait_for_save: bool = True,
        clear_metadata: bool = False,
        connector_metadata=None,
        **kwargs,
    ) -> None:
        # save_kv_layer() validates connector_metadata in kwargs for async
        # producers.  Keep it separate in this helper's signature for the
        # bind operation, but forward it as well; otherwise the connector only
        # sees the metadata in its mutable state and the async-producer check
        # fails.
        save_kwargs = dict(kwargs)
        if connector_metadata is not None:
            # Async producers clear the connector's bound metadata before
            # returning the output. Rebind it here so wait_for_save() can
            # access the metadata after the deferred model execution.
            kv_connector.bind_connector_metadata(connector_metadata)
            save_kwargs["connector_metadata"] = connector_metadata
        kv_connector.save_kv_layer(
            layer_name=None,
            kv_layer=None,
            attn_metadata=None,
            **save_kwargs,
        )
        # wait_for_save() has no metadata arguments in the vLLM connector API
        # used by NIXL.  The cache information belongs to save_kv_layer();
        # forwarding it here makes NixlBaseConnector raise TypeError.
        if wait_for_save:
            kv_connector.wait_for_save()
        output.finished_sending, output.finished_recving = kv_connector.get_finished(
            finished_req_ids
        )
        output.invalid_block_ids = kv_connector.get_block_ids_with_load_errors()
        output.kv_connector_stats = kv_connector.get_kv_connector_stats()
        output.kv_cache_events = kv_connector.get_kv_connector_kv_cache_events()
        if clear_metadata:
            kv_connector.clear_connector_metadata()

    @staticmethod
    def maybe_get_kv_connector_output(
        scheduler_output: SchedulerOutput, **kwargs
    ) -> AbstractContextManager[KVConnectorOutput | None]:
        return (
            QaicModelRunnerAoT._get_kv_connector_output(scheduler_output, **kwargs)
            if has_kv_transfer_group()
            else nullcontext()
        )

    # This context manager must be used within an active forward context.
    # It encapsulates the entire KV connector lifecycle within execute_model
    @staticmethod
    @contextmanager
    def _get_kv_connector_output(
        scheduler_output: SchedulerOutput,
        wait_for_save: bool = True,
        defer_save: bool = False,
        **kwargs,
    ) -> Generator[KVConnectorOutput, None, None]:
        output = KVConnectorOutput()

        # Update KVConnector with the KVConnector metadata forward().
        kv_connector = get_kv_transfer_group()
        assert isinstance(kv_connector, KVConnectorBase)
        assert scheduler_output.kv_connector_metadata is not None
        kv_connector.bind_connector_metadata(scheduler_output.kv_connector_metadata)

        # Background KV cache transfers happen here.
        # These transfers are designed to be async and the requests
        # involved may be disjoint from the running requests.
        # Do this here to save a collective_rpc.
        kv_connector.start_load_kv(get_forward_context(), **kwargs)
        try:
            yield output
        finally:
            if not defer_save:
                QaicModelRunnerAoT._save_kv_and_finalize_connector_output(
                    kv_connector,
                    output,
                    scheduler_output.finished_req_ids,
                    wait_for_save=wait_for_save,
                    clear_metadata=True,
                    **kwargs,
                )


@contextmanager
def _torch_cuda_wrapper():
    class _EventPlaceholder:
        def __init__(self, *args, **kwargs) -> None:
            self.record = lambda: None
            self.synchronize = lambda: None

    class _StreamPlaceholder:
        def __init__(self, *args, **kwargs) -> None:
            pass

    cuda_event = torch.Event
    cuda_cuda_event = torch.cuda.Event
    cuda_stream = torch.cuda.Stream
    try:
        torch.Event = _EventPlaceholder
        torch.cuda.Event = _EventPlaceholder
        torch.cuda.Stream = _StreamPlaceholder
        yield
    finally:
        torch.Event = cuda_event
        torch.cuda.Event = cuda_cuda_event
        torch.cuda.Stream = cuda_stream


def reorder_batch_to_split_decodes_and_prefills(
    input_batch: InputBatch,
    scheduler_output: SchedulerOutput,
) -> tuple[bool, int, int]:
    """
    Modified from the original method in utils to customize it for qaic

    Reorders the batch to split into prefill and decode requests; places all
    decode requests at the front of the batch.
    Returns:
        True if the batch was modified, False otherwise.
    """
    decodes = []
    prefills = []
    num_decode_tokens = 0
    num_prefill_tokens = 0

    for i, req_id in enumerate(input_batch.req_ids):
        num_tokens = scheduler_output.num_scheduled_tokens[req_id]
        req_index = input_batch.req_id_to_index.get(req_id)
        if (
            input_batch.num_computed_tokens_cpu[req_index]
            < input_batch.num_prompt_tokens[req_index]
        ):
            prefills.append(i)
            num_prefill_tokens += num_tokens
        else:
            decodes.append(i)
            num_decode_tokens += num_tokens
    num_decodes = len(decodes)
    num_prefills = len(prefills)
    modified_batch = False

    for i in range(1, min(num_decodes, num_prefills) + 1):
        decode_idx = decodes[num_decodes - i]
        if decode_idx < num_decodes:
            break

        input_batch.swap_states(prefills[i - 1], decode_idx)
        modified_batch = True

    return modified_batch, num_decodes, num_decode_tokens


@contextmanager
def _torch_qaic_wrapper():
    cuda_event = torch.Event
    cuda_stream = torch.cuda.Stream
    try:
        torch.Event = qaic.Event
        torch.cuda.Stream = qaic.Stream
        yield
    finally:
        torch.Event = cuda_event
        torch.cuda.Stream = cuda_stream


@contextmanager
def optional_qaic_profiling(profiling_dir, profiling_wrapper, **kwargs):
    if profiling_dir is not None:
        world_rank = dist.get_rank() if dist.is_initialized() else 0
        lrt_trace_dir = f"lrt_trace_iter{kwargs.pop('profiling_iter')}_pid{world_rank}"
        kwargs["dump_dir"] = os.path.join(profiling_dir, lrt_trace_dir)
        with profiling_wrapper(**kwargs) as model:
            yield model
    else:
        yield kwargs["model"]
