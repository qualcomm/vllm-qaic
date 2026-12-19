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

MAX_TOP_K_IDS = 1024


def _qaic_apply_top_k_top_p_fast(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """Top-k/top-p on the largest logits, like QEff on-device sampling.

    Rows the largest logits cannot decide exactly fall back to the full sort.
    The logits tensor may be updated in-place.
    """
    if p is None:
        return logits if k is None else apply_top_k_only(logits, k)

    thresholds, needs_sort, *_ = _qaic_top_k_top_p_thresholds(logits, k, p)
    rows = needs_sort.nonzero().view(-1)
    sorted_rows = None
    if rows.numel():
        sorted_rows = apply_top_k_top_p_pytorch(
            logits[rows], None if k is None else k[rows], p[rows]
        )
    logits.masked_fill_(logits < thresholds, -float("inf"))
    if sorted_rows is not None:
        logits[rows] = sorted_rows
    return logits


def _qaic_top_k_top_p_thresholds(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Per-row kept-logit thresholds and the top logits they come from."""
    batch_size, vocab_size = logits.shape
    top_ks = torch.full((batch_size,), vocab_size) if k is None else k.to(torch.long)
    has_k = top_ks < vocab_size
    max_k = int(top_ks.masked_fill(~has_k, 0).max())
    max_top_k_ids = max_k if bool(has_k.all()) else max(MAX_TOP_K_IDS, max_k)
    max_top_k_ids = min(max_top_k_ids, vocab_size - 1)

    # Top K (one extra value to detect ties at the cut-offs)
    topk_values, topk_indices = torch.topk(logits, k=max_top_k_ids + 1, dim=1)
    topk_values_asc = topk_values.flip(dims=[1])
    next_values = topk_values_asc[:, 0]
    topk_values_asc = topk_values_asc[:, 1:]
    top_ks = top_ks.clamp(max=max_top_k_ids)
    # True values in this mask indicate the positions of the non-top K values
    topk_mask = torch.arange(max_top_k_ids).unsqueeze(0) < (
        max_top_k_ids - top_ks
    ).unsqueeze(1)
    kth_values = topk_values_asc.gather(1, (max_top_k_ids - top_ks).unsqueeze(1))
    topk_values_asc = topk_values_asc.masked_fill(topk_mask, -float("inf"))

    # Top P (probabilities over the whole vocab, or over the top K if set)
    log_norm = torch.where(
        has_k.unsqueeze(1),
        topk_values_asc.logsumexp(dim=1, keepdim=True),
        logits.logsumexp(dim=1, keepdim=True),
    )
    top_probs = (topk_values_asc - log_norm).exp_()
    topk_probs_sum = top_probs.cumsum(dim=1)
    outside_probs = 1 - topk_probs_sum[:, -1:]
    top_p_mask = topk_probs_sum + outside_probs <= 1 - p.unsqueeze(1)
    top_p_mask[:, -1] = False
    top_p_mask |= topk_mask
    no_p = p >= 1.0
    top_p_mask[no_p] = topk_mask[no_p]
    num_masked = top_p_mask.sum(dim=1, keepdim=True)
    thresholds = topk_values_asc.gather(1, num_masked)
    thresholds[no_p & ~has_k] = -float("inf")

    # Rows that need the full sort: candidates do not reach p, or ties at
    # the top-p or top-k cut-off that the sort would break by position.
    all_values_asc = torch.cat([next_values.unsqueeze(1), topk_values_asc], dim=1)
    below_values = all_values_asc.gather(1, num_masked).squeeze(1)
    thresholds_1d = thresholds.squeeze(1)
    top_p_tied = (num_masked.squeeze(1) > max_top_k_ids - top_ks) & (
        below_values == thresholds_1d
    )
    top_k_tied = (
        has_k
        & (next_values == kth_values.squeeze(1))
        & (thresholds_1d == kth_values.squeeze(1))
    )
    short = ~has_k & (outside_probs.squeeze(1) > 1 - p)
    needs_sort = ~no_p & (top_p_tied | top_k_tied | short)
    return thresholds, needs_sort, topk_values, topk_indices, next_values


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
