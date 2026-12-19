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


topk_topp_sampler.random_sample = _qaic_random_sample_cdf
