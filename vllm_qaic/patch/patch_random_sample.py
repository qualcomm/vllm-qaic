# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm/vllm/v1/sample/ops/topk_topp_sampler.py

"""Replace random_sample with inverse-CDF sampling (VLLM_QAIC_USE_CDF_SAMPLER)."""

import torch

from vllm.v1.sample.ops import topk_topp_sampler
from vllm.v1.sample.ops.topk_topp_sampler import (
    TopKTopPSampler,
    apply_top_k_top_p_pytorch,
)

from vllm_qaic.patch.patch_topk_topp_sampler import (
    _qaic_top_k_top_p_thresholds,
    fast_topp_en,
    triton_en,
)

_upstream_random_sample = topk_topp_sampler.random_sample


def _draw_uniform(
    num_rows: int, generators: dict[int, torch.Generator], dtype: torch.dtype
) -> torch.Tensor:
    """One uniform draw per row, honouring per-request generators."""
    uniform = torch.empty((num_rows, 1), dtype=dtype)
    if len(generators) != num_rows:
        uniform.uniform_()
    for i, generator in generators.items():
        uniform[i].uniform_(generator=generator)
    return uniform


def _sample_from_cdf(probs: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    """Invert the running sum of probs at uniform. Overwrites probs."""
    cdf = probs.cumsum_(dim=-1)
    total = cdf[:, -1:]
    uniform = uniform.mul(total).clamp_max_(total.nextafter(torch.zeros_like(total)))
    sampled = torch.searchsorted(cdf, uniform, right=True)
    return sampled.clamp_max_(probs.shape[-1] - 1).view(-1)


def _qaic_random_sample_cdf(
    probs: torch.Tensor,
    generators: dict[int, torch.Generator],
    use_fp64_gumbel: bool = False,
) -> torch.Tensor:
    """Sample with one uniform draw per row. Overwrites probs."""
    if use_fp64_gumbel or probs.device.type != "cpu":
        return _upstream_random_sample(probs, generators, use_fp64_gumbel)
    uniform = _draw_uniform(probs.shape[0], generators, probs.dtype)
    return _sample_from_cdf(probs, uniform)


def _qaic_forward_native_shortlist(
    self,
    logits: torch.Tensor,
    generators: dict[int, torch.Generator],
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sample from the top-k/top-p shortlist instead of the full vocab."""
    if (
        p is None
        or self.use_fp64_gumbel
        or logits.device.type != "cpu"
        or self.logprobs_mode in ("processed_logits", "processed_logprobs")
    ):
        return _upstream_forward_native(self, logits, generators, k, p)

    thresholds, needs_sort, values, indices, _ = _qaic_top_k_top_p_thresholds(
        logits, k, p
    )
    uniform = _draw_uniform(logits.shape[0], generators, torch.float32)
    tokens = torch.empty(logits.shape[0], dtype=torch.long)
    full = needs_sort | thresholds.squeeze(1).isneginf()

    rows = full.nonzero().view(-1)
    if rows.numel():
        sub = logits[rows]
        sort = needs_sort[rows]
        if sort.any():
            sort_rows = rows[sort]
            sub[sort] = apply_top_k_top_p_pytorch(
                sub[sort], None if k is None else k[sort_rows], p[sort_rows]
            )
        probs = sub.softmax(dim=-1, dtype=torch.float32)
        tokens[rows] = _sample_from_cdf(probs, uniform[rows])

    rows = (~full).nonzero().view(-1)
    if rows.numel():
        ids, order = indices[rows].sort(dim=1)
        vals = values[rows].gather(1, order)
        vals.masked_fill_(vals < thresholds[rows], -float("inf"))
        probs = vals.softmax(dim=-1, dtype=torch.float32)
        picked = _sample_from_cdf(probs, uniform[rows])
        tokens[rows] = ids.gather(1, picked.unsqueeze(1)).view(-1)
    return tokens, None


topk_topp_sampler.random_sample = _qaic_random_sample_cdf

if fast_topp_en and not triton_en:
    _upstream_forward_native = TopKTopPSampler.forward_native
    TopKTopPSampler.forward_native = _qaic_forward_native_shortlist
