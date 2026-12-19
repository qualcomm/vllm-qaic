# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm/vllm/v1/sample/ops/topk_topp_sampler.py

"""Gate the sampler's Triton top-k/top-p kernel behind VLLM_QAIC_TRITON_TOPK_TOPP.

Upstream ``apply_top_k_top_p`` picks its implementation implicitly, from
``HAS_TRITON`` plus a CUDA-tuned batch-size heuristic: the Triton kernel at batch
>= 8, the PyTorch sort below it. This replaces the function with a version where the
flag is the only thing that decides: ``VLLM_QAIC_TRITON_TOPK_TOPP=1`` routes to
``apply_top_k_top_p_triton`` at any batch size, and anything else routes to the
PyTorch implementation. The flag is resolved once at import through
``triton_op_enabled()``, the same infrastructure as the per-op CustomOp flags.

``VLLM_QAIC_USE_FAST_TOPP=1`` replaces the PyTorch sort with a partial top-k.
"""

import torch

from vllm.v1.sample.ops import topk_topp_sampler
from vllm.v1.sample.ops.topk_topp_sampler import (
    apply_top_k_only,
    apply_top_k_top_p_pytorch,
)

import vllm_qaic.envs as qaic_envs
from vllm_qaic.ops._triton_flags import triton_op_enabled

triton_en = triton_op_enabled("TOPK_TOPP")
fast_topp_en = qaic_envs.VLLM_QAIC_USE_FAST_TOPP

_FAST_TOPP_CANDIDATES = 1024


def _qaic_apply_top_k_top_p_fast(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """Top-k/top-p on the largest logits only; same mask as the sort.

    Rows whose top candidates do not cover p fall back to the full sort.
    The logits tensor may be updated in-place.
    """
    if p is None:
        return logits if k is None else apply_top_k_only(logits, k)

    num_rows, vocab_size = logits.shape
    top_k = (
        torch.full((num_rows,), vocab_size, dtype=torch.long)
        if k is None
        else k.to(torch.long)
    )
    has_k = top_k < vocab_size
    k_max = int(top_k.masked_fill(~has_k, 0).max())
    m = k_max if bool(has_k.all()) else max(_FAST_TOPP_CANDIDATES, k_max)
    m = min(m, vocab_size - 1)

    vals = logits.topk(m + 1, dim=-1).values
    kth_next = vals.gather(1, top_k.clamp(max=m).unsqueeze(1)).squeeze(1)
    vals = vals[:, :m]
    in_k = torch.arange(m).unsqueeze(0) < top_k.unsqueeze(1)
    vals.masked_fill_(~in_k, -float("inf"))
    lse = torch.where(
        has_k.unsqueeze(1),
        vals.logsumexp(-1, keepdim=True),
        logits.logsumexp(-1, keepdim=True),
    )
    probs = (vals - lse).exp_()
    csum = probs.cumsum(-1)
    num_keep = (csum - probs < p.unsqueeze(1)).logical_and_(in_k).sum(-1)
    num_keep.clamp_(min=1)

    no_p = p >= 1.0
    num_keep = torch.where(no_p, top_k.clamp(max=m), num_keep)
    thresh = vals.gather(1, (num_keep - 1).unsqueeze(1))
    thresh[no_p & ~has_k] = -float("inf")

    covered = has_k | no_p | (csum[:, -1] >= p)
    next_val = vals.gather(1, num_keep.clamp(max=m - 1).unsqueeze(1)).squeeze(1)
    tied = (num_keep < m) & (next_val == thresh.squeeze(1))
    kth = vals.gather(1, (top_k.clamp(max=m) - 1).unsqueeze(1)).squeeze(1)
    tied |= has_k & (kth_next == kth) & (thresh.squeeze(1) == kth)
    covered &= no_p | ~tied
    rows = (~covered).nonzero().view(-1)
    sorted_rows = None
    if rows.numel():
        sorted_rows = apply_top_k_top_p_pytorch(
            logits[rows], None if k is None else k[rows], p[rows]
        )
    logits.masked_fill_(logits < thresh, -float("inf"))
    if sorted_rows is not None:
        logits[rows] = sorted_rows
    return logits


def _qaic_apply_top_k_top_p(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """Apply top-k/top-p masks, on Triton only when the QAIC flag is set.

    The logits tensor may be updated in-place.
    """
    if p is None and k is None:
        return logits

    if triton_en:
        from vllm.v1.sample.ops.topk_topp_triton import apply_top_k_top_p_triton

        return apply_top_k_top_p_triton(logits, k, p)

    if fast_topp_en:
        return _qaic_apply_top_k_top_p_fast(logits, k, p)

    return apply_top_k_top_p_pytorch(logits, k, p)


topk_topp_sampler.apply_top_k_top_p = _qaic_apply_top_k_top_p
