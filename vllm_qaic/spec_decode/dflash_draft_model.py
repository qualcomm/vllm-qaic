# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
"""QAIC DFlash speculative decoding proposer."""

from typing import TYPE_CHECKING

import numpy as np
from QEfficient.generation.text_generation_inference import get_compilation_dims

from vllm.config import VllmConfig
from vllm_qaic.logger import init_logger
from vllm_qaic.model_loader.qaic import load_qaic_model
from vllm_qaic.model_loader.qaic_session_np import VLLM_KV_CACHE_PREFIX

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_input_batch import InputBatch

logger = init_logger(__name__)


def _extract_mask_token_id(add_cfg: dict, dlm_hf) -> int:
    """DFlash mask token id from dflash_cfg, else the DLM dflash_config section."""
    dflash_cfg = add_cfg.get("dflash_cfg")
    if isinstance(dflash_cfg, dict) and dflash_cfg.get("mask_token_id") is not None:
        return int(dflash_cfg["mask_token_id"])
    dflash_section = getattr(dlm_hf, "dflash_config", None)
    if dflash_section is not None and not isinstance(dflash_section, dict):
        dflash_section = dflash_section.to_dict()
    if isinstance(dflash_section, dict) and "mask_token_id" in dflash_section:
        return int(dflash_section["mask_token_id"])
    raise ValueError(
        "DFlash: could not determine mask_token_id from the DLM config "
        "(additional_config['dflash_cfg'] / dflash_config.mask_token_id both missing)."
    )


class _ReqState:
    """Per-request DFlash state."""

    __slots__ = (
        "dlm_candidates",
        "position_counter",
        "candidates_from_prefill",
    )

    def __init__(self) -> None:
        self.dlm_candidates: np.ndarray | None = None
        self.position_counter: int = 0
        self.candidates_from_prefill: bool = False


class QaicDFlashProposer:
    """DFlash draft-model proposer for QAIC."""

    def __init__(self, draft_vllm_config: VllmConfig) -> None:
        assert not draft_vllm_config.scheduler_config.async_scheduling, (
            "QaicDFlashProposer requires synchronous scheduling "
            "(async_scheduling=False)."
        )
        self._draft_vllm_config = draft_vllm_config
        spec_config = draft_vllm_config.speculative_config
        # Public num_speculative_tokens is block_size - 1 (bonus token in slot 0).
        self.block_size: int = spec_config.num_speculative_tokens + 1
        self.target_seq_len: int = self.block_size
        self.context_kv = False
        self._context_sliding_layers = {
            index
            for index, layer_type in enumerate(
                getattr(draft_vllm_config.model_config.hf_config, "layer_types", None)
                or []
            )
            if layer_type == "sliding_attention"
        }
        self.decode_bsz: int = draft_vllm_config.scheduler_config.max_num_seqs

        # Runner sets tlm_prefill_seq_len from the loaded TLM before load_model().
        add_cfg = draft_vllm_config.additional_config or {}
        tgt_qaic_cfg = add_cfg.get("override_qaic_config") or {}
        self.tlm_prefill_seq_len: int = int(tgt_qaic_cfg.get("prefill_seq_len", 0))
        self.num_sub_blocks: int = 0

        dlm_hf = draft_vllm_config.model_config.hf_config
        self.mask_token_id: int = _extract_mask_token_id(add_cfg, dlm_hf)
        self.hidden_size: int = draft_vllm_config.model_config.get_hidden_size()
        self.vocab_size: int = draft_vllm_config.model_config.get_vocab_size()
        self.max_model_len: int = draft_vllm_config.model_config.max_model_len

        self._mask_row = np.full(
            (self.block_size,),
            self.mask_token_id,
            dtype=np.int64,
        )

        # Reusable DLM input buffers; inactive slots carry sentinels so the
        # hardware skips their KV writes.
        self._dlm_input_ids = np.tile(self._mask_row, (self.decode_bsz, 1))
        self._dlm_position_ids = np.full(
            (self.decode_bsz, self.block_size), -1, dtype=np.int64
        )
        self._dlm_position_ids_target = np.full(
            (self.decode_bsz, self.block_size), -1, dtype=np.int64
        )
        self._dlm_target_hidden = np.zeros(
            (self.decode_bsz, self.block_size, self.hidden_size),
            dtype=np.float32,
        )
        self._dlm_batch_index = np.full((self.decode_bsz, 1), -1, dtype=np.int64)

        self._dlm_logits_buf: np.ndarray | None = None
        self._req_state: dict[str, _ReqState] = {}
        self._prefill_pending: list[dict] = []

    def load_model(self) -> None:
        override = (self._draft_vllm_config.additional_config or {}).get(
            "override_qaic_config"
        ) or {}
        if self.context_kv:
            qaic_config = dict(override.get("qaic_config") or {})
            width = qaic_config.get("dflash_target_seq_len", self.block_size)
            if width != self.block_size:
                raise ValueError(
                    "Context-KV mode requires block-sized DLM target inputs."
                )
            qaic_config["dflash_target_seq_len"] = self.block_size
            override = {
                **override,
                "kv_cache_prefix": VLLM_KV_CACHE_PREFIX,
                "split_model_io": True,
                "qaic_config": qaic_config,
            }
        requested_target_seq_len = (override.get("qaic_config") or {}).get(
            "dflash_target_seq_len"
        )
        target_seq_len = (
            self.tlm_prefill_seq_len
            if requested_target_seq_len is None
            else requested_target_seq_len
        )
        if (
            type(target_seq_len) is not int
            or target_seq_len < self.block_size
            or target_seq_len % self.block_size
            or self.tlm_prefill_seq_len <= 0
            or self.tlm_prefill_seq_len % target_seq_len
        ):
            raise ValueError(
                "DFlash DLM target length must be a multiple of block_size "
                "and divide the TLM prefill length."
            )
        # Use the TLM width, not the draft's block-sized noise specialization.
        # Keep an omitted override compatible with legacy block-width QPCs.
        qaic_config = dict(override.get("qaic_config") or {})
        if target_seq_len != self.block_size:
            qaic_config["dflash_target_seq_len"] = target_seq_len
        else:
            qaic_config.pop("dflash_target_seq_len", None)
        self._draft_vllm_config.additional_config = {
            **(self._draft_vllm_config.additional_config or {}),
            "override_qaic_config": {**override, "qaic_config": qaic_config},
        }
        logger.info(
            "Loading DFlash DLM %s (block_size=%d, decode_bsz=%d, "
            "tlm_prefill_seq_len=%d, mask_token_id=%d) ...",
            self._draft_vllm_config.model_config.model,
            self.block_size,
            self.decode_bsz,
            self.tlm_prefill_seq_len,
            self.mask_token_id,
        )
        self.model = load_qaic_model(self._draft_vllm_config, "draft")
        if self.context_kv and not self.model.kv_cache_info:
            raise ValueError(
                "Context-KV mode requires a draft QPC with cache-transfer bindings."
            )
        cache_shapes = [info[0] for info in self.model.kv_cache_info]
        if any(len(s) != 4 or s[2] <= 0 for s in cache_shapes):
            raise ValueError(
                "DFlash DLM QPC requires rank-4 KV caches with positive capacity."
            )
        # Standalone QPCs can keep KV internal, with no transfer bindings.
        capacity = (
            min(s[2] for s in cache_shapes)
            if cache_shapes
            else get_compilation_dims(self.model.qpc_path)[1]
        )
        if capacity <= 0:
            raise ValueError("DFlash DLM QPC requires positive KV capacity.")
        self.max_model_len = min(self.max_model_len, capacity)
        target_info = self.model.get_io_shape_and_dtype("target_hidden")
        position_info = self.model.get_io_shape_and_dtype("position_ids_target")
        if target_info is None or position_info is None:
            raise ValueError("DFlash DLM QPC is missing target inputs.")
        target_shape = target_info[0]
        if (
            len(target_shape) != 3
            or target_shape[0] != self.decode_bsz
            or target_shape[2] != self.hidden_size
            or position_info[0] != target_shape[:2]
        ):
            raise ValueError("DFlash DLM QPC target shapes do not match the model.")
        self.target_seq_len = target_shape[1]
        if (
            requested_target_seq_len is not None
            and requested_target_seq_len != self.target_seq_len
        ):
            raise ValueError(
                f"DFlash DLM QPC target length is {self.target_seq_len}, but "
                f"{requested_target_seq_len} was requested. Supply a matching QPC "
                "or omit the DLM QPC path to compile one."
            )
        if (
            self.target_seq_len < self.block_size
            or self.target_seq_len % self.block_size
            or self.tlm_prefill_seq_len % self.target_seq_len
        ):
            raise ValueError(
                "DFlash DLM target length must be a multiple of block_size "
                "and divide the TLM prefill length."
            )
        self.num_sub_blocks = self.tlm_prefill_seq_len // self.target_seq_len
        self._dlm_position_ids_target = np.full(
            (self.decode_bsz, self.target_seq_len), -1, dtype=np.int64
        )
        self._dlm_target_hidden = np.zeros(target_shape, dtype=np.float32)
        logger.info(
            "DFlash DLM target length=%d, noise length=%d, prefill calls/chunk=%d",
            self.target_seq_len,
            self.block_size,
            self.num_sub_blocks,
        )
        # DLM logits output shape: (decode_bsz, block_size, vocab).
        self._dlm_logits_buf = np.zeros(
            (self.decode_bsz, self.block_size, self.vocab_size),
            dtype=np.float32,
        )

    def _state_for(self, req_id: str) -> _ReqState:
        st = self._req_state.get(req_id)
        if st is None:
            st = _ReqState()
            self._req_state[req_id] = st
        return st

    def _gc_finished_reqs(self, alive: set[str]) -> None:
        """Drop state for requests no longer in the input batch."""
        for req_id in list(self._req_state.keys()):
            if req_id not in alive:
                del self._req_state[req_id]

    def _reset_dlm_inputs(self) -> None:
        """Reset inactive-slot sentinels before active rows are filled."""
        self._dlm_input_ids[:] = self._mask_row
        self._dlm_position_ids[:] = -1
        self._dlm_position_ids_target[:] = -1
        if self.target_seq_len != self.block_size:
            self._dlm_target_hidden.fill(0)
        self._dlm_batch_index[:] = -1

    def build_prefill_pending(
        self,
        prefill_cum_sum: np.ndarray,
        prefill_positions: np.ndarray,
        prefill_block_ids: np.ndarray,
        prefill_is_partial: np.ndarray,
        hidden_states_prefill: np.ndarray | None,
        hidden_state_chunks: list[np.ndarray],
        prefill_req_ids: list[str],
    ) -> None:
        """Map per-chunk TLM hidden states into DLM prefill work items."""
        pending: list[dict] = []
        chunk_idx = 0
        tok_start = 0
        for req_i, tok_end in enumerate(prefill_cum_sum):
            req_n_tokens = int(tok_end) - tok_start
            # A request may span multiple TLM prefill chunks (each is
            # tlm_prefill_seq_len tokens); the TLM emits one hidden buffer per
            # chunk, so consume this request's whole run of chunk buffers.
            n_chunks_req = -(-req_n_tokens // self.tlm_prefill_seq_len)  # ceil
            req_positions = prefill_positions[..., tok_start:tok_end]
            req_block_ids = prefill_block_ids[req_i : req_i + 1]
            req_logits = (
                hidden_states_prefill[req_i : req_i + 1]
                if hidden_states_prefill is not None
                else None
            )
            req_id = prefill_req_ids[req_i]
            pending.append(
                {
                    "target_hidden": hidden_state_chunks[
                        chunk_idx : chunk_idx + n_chunks_req
                    ],
                    "prefill_positions": req_positions,
                    "prefill_cum_sum": np.array(
                        [req_n_tokens], dtype=prefill_cum_sum.dtype
                    ),
                    "batch_indices": req_block_ids,
                    "prefill_is_partial": prefill_is_partial[req_i : req_i + 1],
                    "last_chunk_logits": req_logits,
                    "req_id": req_id,
                }
            )
            chunk_idx += n_chunks_req
            tok_start = int(tok_end)

        self._prefill_pending = pending

    def prefill_from_context_kv(
        self,
        req_id: str,
        slot: int,
        caches: list[np.ndarray],
        length: int,
        logits: np.ndarray,
        target_hidden: np.ndarray | None = None,
    ) -> None:
        """Import prompt KV and seed one block without replaying the DLM prompt."""
        if length <= 0 or not caches or len(caches) != len(self.model.kv_cache_info):
            raise ValueError("DFlash handoff lacks draft context caches.")
        imported = []
        for index, (buffer, (shape, dtype, _, _)) in enumerate(
            zip(caches, self.model.kv_cache_info, strict=True)
        ):
            if (
                buffer.dtype != dtype
                or buffer.ndim != 4
                or buffer.shape[0] != 1
                or buffer.shape[2:] != (length, shape[3])
                or buffer.shape[1] <= 0
                or shape[1] % buffer.shape[1]
            ):
                raise ValueError(
                    "DFlash draft cache layout does not match the handoff."
                )
            if length > shape[2]:
                if index // 2 not in self._context_sliding_layers:
                    raise ValueError("DFlash prompt exceeds a full-attention cache.")
                # The producer exports absolute positions. Sliding draft layers
                # store the latest window at position % physical capacity.
                capacity = shape[2]
                ring = np.empty((1, buffer.shape[1], capacity, shape[3]), dtype=dtype)
                offset = length % capacity
                tail = buffer[:, :, -capacity:]
                ring[:, :, offset:] = tail[:, :, : capacity - offset]
                ring[:, :, :offset] = tail[:, :, capacity - offset :]
                buffer = ring
            if buffer.shape[1] != shape[1]:
                buffer = np.repeat(buffer, shape[1] // buffer.shape[1], axis=1)
            imported.append(buffer)
        state = self._state_for(req_id)
        state.position_counter = length - 1
        if length + self.block_size > self.max_model_len:
            state.dlm_candidates = None
            state.candidates_from_prefill = False
            return
        self._reset_dlm_inputs()
        self._dlm_target_hidden.fill(0)
        if target_hidden is not None:
            # Hybrid targets defer exactly one prompt token to the consumer.
            self._dlm_target_hidden[0, 0] = target_hidden[0, 0]
            self._dlm_position_ids_target[0, 0] = length - 1
        self._dlm_input_ids[0, 0] = int(np.argmax(logits[0]))
        self._dlm_position_ids[0] = np.arange(length, length + self.block_size)
        self._dlm_batch_index[0, 0] = slot
        inputs = {
            "input_ids": self._dlm_input_ids,
            "position_ids": self._dlm_position_ids,
            "position_ids_target": self._dlm_position_ids_target,
            "target_hidden": self._dlm_target_hidden,
            "batch_index": self._dlm_batch_index,
            "logits": self._dlm_logits_buf,
        }
        index = self.model.session.np_run(
            inputs, is_prefill=True, kv_handoff=(imported, slot)
        )
        self.model.session.complete_inf(index, is_prefill=True)
        state.dlm_candidates = self._dlm_logits_buf[0].argmax(axis=-1).astype(np.int64)
        state.candidates_from_prefill = True

    def queue_prefill(
        self,
        req_id: str,
        slot: int,
        target_hidden: np.ndarray,
        length: int,
        logits: np.ndarray,
    ) -> None:
        """Own a completed prompt's features before its handoff buffer is released."""
        if target_hidden.shape != (length, self.hidden_size):
            raise ValueError("DFlash features do not match the prompt.")
        width = self.tlm_prefill_seq_len
        hidden = np.zeros(
            (-(-length // width), 1, width, self.hidden_size), dtype=target_hidden.dtype
        )
        hidden.reshape(-1, self.hidden_size)[:length] = target_hidden
        self._prefill_pending.append(
            {
                "target_hidden": list(hidden),
                "prefill_positions": np.arange(length, dtype=np.int64),
                "prefill_cum_sum": np.array([length], dtype=np.int64),
                "batch_indices": np.array([slot], dtype=np.int64),
                "prefill_is_partial": np.array([False]),
                "last_chunk_logits": logits,
                "req_id": req_id,
            }
        )

    def update_prefill_kv(self) -> None:
        """Drain pending DLM prefill work items; no-op when nothing pending."""
        for ctx in self._prefill_pending:
            self.prefill_step(**ctx)
        self._prefill_pending = []

    def prefill_step(
        self,
        target_hidden: list[np.ndarray],
        prefill_positions: np.ndarray,
        prefill_cum_sum: np.ndarray,
        batch_indices: np.ndarray,
        prefill_is_partial: np.ndarray,
        last_chunk_logits: np.ndarray | None,
        req_id: str,
    ) -> None:
        """Advance DLM KV cache for one TLM prefill chunk."""
        assert prefill_cum_sum.shape[0] == 1, (
            "DFlash prefill_step expects a single request per step; "
            f"got prefill_cum_sum={prefill_cum_sum}."
        )
        n_tokens = int(prefill_cum_sum[0])
        # target_hidden is this request's run of per-chunk TLM hidden buffers
        # (each a (1, tlm_prefill_seq_len, hidden) array); a request spans more
        # than one when the scheduler feeds >1 chunk in a single step.
        n_chunks = len(target_hidden)
        total_width = n_chunks * self.tlm_prefill_seq_len
        assert n_tokens <= total_width, (
            f"DFlash chunk span {n_tokens} exceeds {n_chunks} x prefill_seq_len "
            f"{self.tlm_prefill_seq_len}."
        )

        st = self._state_for(req_id)
        is_final_chunk = not bool(prefill_is_partial[0])
        block_size = self.block_size
        last_pos = int(prefill_positions[n_tokens - 1])
        # Once the next noise block cannot fit, this request stays TLM-only.
        if last_pos + block_size >= self.max_model_len:
            st.position_counter = last_pos
            st.dlm_candidates = None
            st.candidates_from_prefill = False
            return
        target_seq_len = self.target_seq_len
        active_slot = 0
        active_kv_slot = int(batch_indices[0])

        positions_padded = np.full(
            (total_width,),
            -1,
            dtype=np.int64,
        )
        positions_padded[:n_tokens] = prefill_positions[:n_tokens]
        pfl = self.tlm_prefill_seq_len

        def _hidden_subblock(sub_start: int) -> np.ndarray:
            # A block never straddles a chunk boundary (tlm_prefill_seq_len is a
            # multiple of target_seq_len), so a sub-block lives in one chunk.
            chunk_of = sub_start // pfl
            within = sub_start - chunk_of * pfl
            return np.ascontiguousarray(
                target_hidden[chunk_of][0, within : within + target_seq_len, :]
            )

        def _run_dlm_one_subblock(
            target_hidden_slice: np.ndarray,
            position_ids_target_row: np.ndarray,
            position_ids_row: np.ndarray,
            input_ids_row: np.ndarray,
        ) -> np.ndarray:
            self._reset_dlm_inputs()
            self._dlm_input_ids[active_slot] = input_ids_row
            # Inactive slots use position_ids=-1 so the hardware skips their KV writes.
            self._dlm_position_ids[active_slot] = position_ids_row
            self._dlm_position_ids_target[active_slot] = position_ids_target_row
            self._dlm_target_hidden[active_slot] = target_hidden_slice
            self._dlm_batch_index[active_slot, 0] = active_kv_slot

            dlm_inputs = {
                "input_ids": self._dlm_input_ids,
                "position_ids": self._dlm_position_ids,
                "position_ids_target": self._dlm_position_ids_target,
                "target_hidden": self._dlm_target_hidden,
                "batch_index": self._dlm_batch_index,
                "logits": self._dlm_logits_buf,
            }
            exec_obj_idx = self.model.session.np_run(dlm_inputs, is_prefill=True)
            self.model.session.complete_inf(exec_obj_idx, is_prefill=True)
            assert self._dlm_logits_buf is not None
            return self._dlm_logits_buf[active_slot]

        if not is_final_chunk:
            n_sub = -(-n_tokens // target_seq_len)  # ceil
            for sub_i in range(n_sub):
                sub_start = sub_i * target_seq_len
                sub_end = sub_start + target_seq_len
                noise_start = int(prefill_positions[min(sub_end, n_tokens) - 1]) + 1
                _run_dlm_one_subblock(
                    _hidden_subblock(sub_start),
                    positions_padded[sub_start:sub_end],
                    np.arange(noise_start, noise_start + block_size, dtype=np.int64),
                    np.full((block_size,), self.mask_token_id, dtype=np.int64),
                )
            st.position_counter = int(prefill_positions[n_tokens - 1])
            return

        # Final chunk: last_sub holds the last real token and receives the bonus.
        last_real_idx = n_tokens - 1
        last_sub = last_real_idx // target_seq_len
        assert last_sub < n_chunks * self.num_sub_blocks, (
            f"DFlash bonus sub-block index {last_sub} out of range "
            f"(total sub-blocks={n_chunks * self.num_sub_blocks})."
        )

        for sub_i in range(last_sub):
            sub_start = sub_i * target_seq_len
            sub_end = sub_start + target_seq_len
            noise_start = int(prefill_positions[sub_end - 1]) + 1
            _run_dlm_one_subblock(
                _hidden_subblock(sub_start),
                positions_padded[sub_start:sub_end],
                np.arange(noise_start, noise_start + block_size, dtype=np.int64),
                np.full((block_size,), self.mask_token_id, dtype=np.int64),
            )

        sub_start = last_sub * target_seq_len
        sub_end = sub_start + target_seq_len
        target_hidden_slice = _hidden_subblock(sub_start)
        position_ids_target_row = positions_padded[sub_start:sub_end]
        # DLM writes its KV at the block_size positions after the last real token.
        position_ids_row = np.arange(
            last_pos + 1,
            last_pos + 1 + block_size,
            dtype=np.int64,
        )
        input_ids_row = np.full((block_size,), self.mask_token_id, dtype=np.int64)
        if last_chunk_logits is not None:
            new_tlm_token = int(np.argmax(last_chunk_logits[0]))
            input_ids_row[0] = new_tlm_token

        active_logits = _run_dlm_one_subblock(
            target_hidden_slice,
            position_ids_target_row,
            position_ids_row,
            input_ids_row,
        )

        st.position_counter = last_pos
        # Slot 0 is the bonus seed; slots 1..block-1 are the drafts.
        st.dlm_candidates = active_logits.argmax(axis=-1).astype(np.int64)
        st.candidates_from_prefill = True

    def propose(
        self,
        input_batch: "InputBatch",
        sampled_token_ids: list[list[int]],
        batch_indices: np.ndarray,
        target_hidden: np.ndarray,
        commit: bool = True,
    ) -> list[list[int]]:
        """Batched DLM forward; commit=False still advances KV but discards drafts."""
        # Like the ordinary draft proposer, initialize prompts before decode.
        self.update_prefill_kv()
        num_reqs = input_batch.num_reqs
        req_ids = input_batch.req_ids[:num_reqs]
        in_decode_phase = (
            input_batch.num_tokens_no_spec[:num_reqs]
            > input_batch.num_prompt_tokens[:num_reqs]
        )

        self._gc_finished_reqs(set(req_ids[:num_reqs]))

        if num_reqs == 0:
            return []

        block_size = self.block_size
        self._reset_dlm_inputs()
        input_ids = self._dlm_input_ids
        position_ids = self._dlm_position_ids
        position_ids_target = self._dlm_position_ids_target
        target_hidden_block = self._dlm_target_hidden
        batch_index = self._dlm_batch_index

        draft_token_ids: list[list[int]] = [[] for _ in range(num_reqs)]
        active_slots: list[int] = []

        for i in range(num_reqs):
            if not in_decode_phase[i]:
                continue
            req_id = req_ids[i]
            st = self._state_for(req_id)
            accepted_seq = sampled_token_ids[i]
            if not accepted_seq:
                continue

            if st.candidates_from_prefill:
                if commit:
                    # Gate open: serve prefill-computed drafts once, then decode.
                    st.candidates_from_prefill = False
                    assert st.dlm_candidates is not None
                    draft_token_ids[i] = st.dlm_candidates[1:].tolist()
                    continue
                # Gate closed: can't serve cached drafts; discard them and fall
                # through to the discarded-decode path so the DLM KV (and
                # position_counter) keeps tracking the TLM instead of freezing.
                st.candidates_from_prefill = False
                st.dlm_candidates = None

            n_advanced = len(accepted_seq)
            new_tlm_token = int(accepted_seq[-1])

            accepted_length = n_advanced - 1
            prev_counter = st.position_counter
            st.position_counter = prev_counter + n_advanced
            # Also protect discarded forwards when the batch-wide gate is closed.
            if st.position_counter + block_size >= self.max_model_len:
                st.dlm_candidates = None
                continue
            row_pids_target = np.arange(
                prev_counter + 1,
                prev_counter + 1 + block_size,
                dtype=np.int64,
            )
            row_pids_target[accepted_length + 1 :] = -1
            position_ids_target[i, :block_size] = row_pids_target

            position_ids[i] = np.arange(
                st.position_counter + 1,
                st.position_counter + 1 + block_size,
                dtype=np.int64,
            )

            input_ids[i, 0] = new_tlm_token
            target_hidden_block[i, :block_size] = target_hidden[i, :block_size, :]
            batch_index[i, 0] = int(batch_indices[i])
            active_slots.append(i)

        if active_slots:
            dlm_inputs = {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "position_ids_target": position_ids_target,
                "target_hidden": target_hidden_block,
                "batch_index": batch_index,
                "logits": self._dlm_logits_buf,
            }
            # DLM is compiled prefill_only=True, so every call is a prefill.
            exec_obj_idx = self.model.session.np_run(dlm_inputs, is_prefill=True)
            self.model.session.complete_inf(exec_obj_idx, is_prefill=True)

            if commit:
                assert self._dlm_logits_buf is not None
                all_candidates = self._dlm_logits_buf.argmax(axis=-1).astype(np.int64)
                for slot in active_slots:
                    st = self._req_state[req_ids[slot]]
                    st.dlm_candidates = all_candidates[slot]
                    draft_token_ids[slot] = all_candidates[slot, 1:].tolist()

        return draft_token_ids
