# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

from __future__ import annotations

import time

import torch

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

import vllm_qaic.envs as qaic_envs
from vllm_qaic._custom_ops import (
    gdn_conv1d_prefill_hexagon,
    gdn_conv1d_update_hexagon,
    gdn_gating_hexagon,
    gdn_recurrent_decode_hexagon,
    gdn_recurrent_prefill_hexagon,
)
from vllm_qaic.logger import init_logger

logger = init_logger(__name__)

# Env-gated timing for diagnosing the GDN forward cost. Set VLLM_QAIC_GDN_TIMING=1.
_GDN_TIMING = qaic_envs.VLLM_QAIC_GDN_TIMING


class QaicQwenGDNAttention(QwenGatedDeltaNetAttention):
    """Qwen3.5 GDN linear-attention layer for QAIC eager mode.

    Reuses the parent layer's projections / conv1d / norm / out_proj and the
    hybrid conv+ssm KV state; the causal conv, gating, and gated delta-rule
    recurrence run on the on-device Hexagon (HVX/HMX) NSP kernels.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Parent __init__ selects forward_cuda on non-CPU/XPU/ROCm platforms
        # (QAIC is "OOT"), which needs triton. Rebind to the QAIC path.
        self._forward_method = self.forward_qaic

    def forward_qaic(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        # --- Part 1: input projections (identical to forward_cpu) ---
        assert not hasattr(self, "in_proj_qkv"), (
            "LoRA (split in_proj_qkv) is not supported on QAIC GDN."
        )
        assert not self.gqa_interleaved_layout, (
            "QAIC GDN expects the Qwen3.5 non-interleaved [q,k,v,z]/[b,a] "
            "layout (gqa_interleaved_layout=False)."
        )

        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        ba, _ = self.in_proj_ba(hidden_states)

        qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        z_size = self.value_dim // self.tp_size
        mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        b, a = ba.chunk(2, dim=-1)

        num_tokens = hidden_states.size(0)
        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        # --- Part 2: core GDN attention (on-device Hexagon kernels) ---
        if _GDN_TIMING:
            _t0 = time.perf_counter()
        self._gdn_core_kernel(mixed_qkv, b, a, core_attn_out)
        if _GDN_TIMING:
            logger.info(
                "[GDN-TIMING] layer=%s num_tokens=%d core=%.1f ms "
                "path=HEXAGON(kernel.cpp)",
                self.prefix,
                num_tokens,
                (time.perf_counter() - _t0) * 1e3,
            )

        # --- Part 3: RMSNormGated + output projection ---
        z_shape_og = z.shape
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.flatten(-2)  # ... h d -> ... (h d)
        out, _ = self.out_proj(core_attn_out)
        return out

    def _gdn_core_kernel(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        """On-device Hexagon (HVX/HMX) GDN core.

        The causal conv, gating, and gated delta-rule recurrence run on the
        NSP kernels in csrc/gdn_core/kernel.cpp. The conv/ssm state stays
        resident on-device — the kernels read and update it in place,
        addressed by KV slot index.
        """
        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            # Profile / warmup run: no metadata, leave zeros.
            return
        assert isinstance(attn_metadata, dict)
        m = attn_metadata[self.prefix]
        assert isinstance(m, GDNAttentionMetadata)
        if m.num_actual_tokens == 0:
            return
        assert m.spec_sequence_masks is None and m.num_accepted_tokens is None, (
            "speculative decode is not supported in QAIC GDN attention."
        )

        state_indices_tensor = m.non_spec_state_indices_tensor
        query_start_loc = m.non_spec_query_start_loc
        assert state_indices_tensor is not None
        assert query_start_loc is not None

        # conv_state: [num_slots, conv_dim, kernel-1] (dim-first) — the kernels
        # expect the dim-first layout; transpose the SD layout to match.
        conv_state = self.kv_cache[0]
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        ssm_state = self.kv_cache[1]  # [num_slots, HV, V, K]

        mixed_qkv = mixed_qkv.contiguous()
        a = a.contiguous()
        b = b.contiguous()

        num_decodes = m.num_decodes
        num_decode_tokens = m.num_decode_tokens
        num_prefills = m.num_prefills
        num_prefill_tokens = m.num_prefill_tokens

        scale = self.head_k_dim**-0.5
        activation = self.activation

        # --- decode requests (batched, 1 token each) ---
        if num_decodes > 0:
            decode_mixed_qkv = mixed_qkv[:num_decode_tokens]
            decode_a = a[:num_decode_tokens]
            decode_b = b[:num_decode_tokens]
            decode_state_indices = state_indices_tensor[:num_decodes]

            # Causal conv update. The kernel indexes conv_state by slot
            # internally and rolls the state in place, so we pass the whole
            # cache + slot ids — no per-token gather/scatter. The
            # gather+scatter this replaces was ~1.2 s/layer/token in eager
            # mode; the kernel itself is ~15 ms.
            decode_conv_out = gdn_conv1d_update_hexagon(
                x=decode_mixed_qkv,
                conv_state=conv_state,
                weight=conv_weights,
                bias=self.conv1d.bias,
                slot_ids=decode_state_indices,
                activation=activation,
            )

            query, key, value = self.rearrange_mixed_qkv(decode_conv_out)
            g, beta = gdn_gating_hexagon(decode_a, decode_b, self.A_log, self.dt_bias)

            attn_out = gdn_recurrent_decode_hexagon(
                q=query.squeeze(0),
                k=key.squeeze(0),
                v=value.squeeze(0),
                g=g,
                beta=beta,
                ssm_state=ssm_state,
                slot_ids=decode_state_indices,
                scale=scale,
            )
            core_attn_out[:num_decode_tokens] = attn_out.to(core_attn_out.dtype)

        # --- prefill requests (varlen) ---
        if num_prefills > 0:
            has_initial_state = m.has_initial_state
            assert has_initial_state is not None

            pstart = num_decode_tokens
            pend = pstart + num_prefill_tokens
            prefill_mixed_qkv = mixed_qkv[pstart:pend]
            prefill_a = a[pstart:pend]
            prefill_b = b[pstart:pend]
            prefill_state_indices = state_indices_tensor[
                num_decodes : num_decodes + num_prefills
            ]
            prefill_query_start_loc = (
                query_start_loc[num_decodes : num_decodes + num_prefills + 1]
                - num_decode_tokens
            )
            prefill_has_initial_state = has_initial_state[
                num_decodes : num_decodes + num_prefills
            ]

            prefill_conv_out = gdn_conv1d_prefill_hexagon(
                x=prefill_mixed_qkv.transpose(0, 1),  # [conv_dim, tokens]
                weight=conv_weights,
                bias=self.conv1d.bias,
                conv_states=conv_state,
                query_start_loc=prefill_query_start_loc,
                cache_indices=prefill_state_indices,
                has_initial_state=prefill_has_initial_state,
                activation=activation,
            ).transpose(0, 1)

            query, key, value = self.rearrange_mixed_qkv(prefill_conv_out)
            g, beta = gdn_gating_hexagon(prefill_a, prefill_b, self.A_log, self.dt_bias)

            attn_out = gdn_recurrent_prefill_hexagon(
                q=query.squeeze(0),
                k=key.squeeze(0),
                v=value.squeeze(0),
                g=g,
                beta=beta,
                ssm_state=ssm_state,
                query_start_loc=prefill_query_start_loc,
                state_indices=prefill_state_indices,
                has_initial_state=prefill_has_initial_state,
                scale=scale,
            )
            core_attn_out[pstart:pend] = attn_out.to(core_attn_out.dtype)

        if not is_conv_state_dim_first():
            # conv_state is a transposed view of self.kv_cache[0]; in-place
            # index writes above already updated the underlying storage.
            pass


def _upgrade_gdn_layers(layers) -> None:
    """Upgrade each decoder layer's QwenGatedDeltaNetAttention to QaicQwenGDNAttention.

    Changes the class of the existing instance in-place (valid because
    QaicQwenGDNAttention is a proper subclass) and rebinds _forward_method.
    This avoids creating a second instance, so there is no duplicate
    static_forward_context registration and weight loading is unaffected.
    """
    upgraded = 0
    for layer in layers:
        if not hasattr(layer, "linear_attn"):
            continue
        attn = layer.linear_attn
        attn.__class__ = QaicQwenGDNAttention
        attn._forward_method = attn.forward_qaic
        upgraded += 1
    logger.info(
        "Initialized QaicQwenGDNAttention on %d GDN layers "
        "(Hexagon NSP kernels for QAIC eager mode).",
        upgraded,
    )


class QaicQwen3_5MoeForConditionalGeneration(Qwen3_5MoeForConditionalGeneration):
    """Qwen3.5-MoE VL model with native QAIC Hexagon GDN attention.

    Registered as the QAIC platform's implementation of
    Qwen3_5MoeForConditionalGeneration. The standard upstream init builds the
    full model; _upgrade_gdn_layers then swaps every linear-attention layer's
    QwenGatedDeltaNetAttention for QaicQwenGDNAttention, which routes the
    causal-conv, gating, and delta-rule recurrence through on-device Hexagon
    (HVX/HMX) NSP kernels instead of Triton/CUDA.
    """

    def __init__(self, *, vllm_config, prefix: str = "model") -> None:
        # vllm's base_loader wraps create_model() with `with torch.device("qaic"):`
        # which is a TorchFunctionMode that intercepts ALL tensor ops — including
        # in-place ops like ones_() / zeros_() — and routes them to QAIC,
        # causing error 500 during parameter initialisation.
        #
        # Popping the outer QAIC mode (temporarily), running super().__init__()
        # bare (no device context = CPU default), then re-pushing the mode lets
        # the entire upstream init run on CPU.  load_weights() moves the
        # named parameters to QAIC afterwards; we move buffers explicitly below.
        # Pop the QAIC device TorchFunctionMode pushed by vllm's base_loader
        # (`with torch.device("qaic"):`), run the upstream init without any
        # device interception, then push it back.  _pop_mode_temporarily is a
        # context manager that handles the push/pop atomically.
        _stack_len = torch.overrides._len_torch_function_stack()
        if _stack_len > 0:
            _qaic_mode = torch.overrides._pop_torch_function_stack()
            try:
                super().__init__(vllm_config=vllm_config, prefix=prefix)
            finally:
                torch.overrides._push_on_torch_function_stack(_qaic_mode)
        else:
            super().__init__(vllm_config=vllm_config, prefix=prefix)

        # Determine the worker's QAIC device from the TP group rank without
        # creating any tensors (which would trigger QAIC ops).
        try:
            from vllm.distributed.parallel_state import get_tp_group

            _local_rank = get_tp_group().rank_in_group
        except Exception:
            _local_rank = 0
        _qaic_device = torch.device("qaic", _local_rank)

        # Move all ViT CPU buffers to QAIC so the ViT forward pass
        # (rot_pos_emb, LayerNorm, etc.) sees tensors on the right device.
        for _mod in self.visual.modules():
            for _bname, _buf in list(_mod.named_buffers(recurse=False)):
                if _buf is not None and _buf.device.type == "cpu":
                    _mod.register_buffer(
                        _bname, _buf.to(_qaic_device), persistent=False
                    )

        _upgrade_gdn_layers(self.language_model.model.layers)

    def load_weights(self, weights):
        """Override to move ViT parameters to QAIC after loading.

        When the QAIC TorchFunctionMode was popped during __init__ (to avoid
        error 500 on fresh devices), ViT parameters were created on CPU.
        load_weights() copies safetensors to those CPU params.  This override
        moves the ViT to QAIC after the super() load so the ViT forward runs
        on the accelerator.
        """
        loaded = super().load_weights(weights)

        try:
            from vllm.distributed.parallel_state import get_tp_group

            _local_rank = get_tp_group().rank_in_group
        except Exception:
            _local_rank = 0
        _qaic_device = torch.device("qaic", _local_rank)

        # Move ALL parameters and buffers to QAIC if still on CPU.
        # This handles both ViT and LLM parameters that ended up on CPU
        # because the QAIC TorchFunctionMode was popped during __init__.
        for _param in self.parameters():
            if _param.device.type == "cpu":
                _param.data = _param.data.to(_qaic_device)
        for _mod in self.modules():
            for _bname, _buf in list(_mod.named_buffers(recurse=False)):
                if _buf is not None and _buf.device.type == "cpu":
                    _mod.register_buffer(
                        _bname, _buf.to(_qaic_device), persistent=False
                    )

        return loaded
