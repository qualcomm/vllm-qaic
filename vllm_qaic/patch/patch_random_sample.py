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


def _qaic_random_sample_cdf(
    probs: torch.Tensor,
    generators: dict[int, torch.Generator],
    use_fp64_gumbel: bool = False,
) -> torch.Tensor:
    """Sample with one uniform draw per row. Overwrites probs."""
    if use_fp64_gumbel or probs.device.type != "cpu":
        return _upstream_random_sample(probs, generators, use_fp64_gumbel)

    num_rows, vocab_size = probs.shape
    uniform = torch.empty((num_rows, 1), dtype=probs.dtype, device=probs.device)
    if len(generators) != num_rows:
        uniform.uniform_()
    for i, generator in generators.items():
        uniform[i].uniform_(generator=generator)

    cdf = probs.cumsum_(dim=-1)
    total = cdf[:, -1:]
    uniform.mul_(total).clamp_max_(total.nextafter(torch.zeros_like(total)))
    sampled = torch.searchsorted(cdf, uniform, right=True)
    return sampled.clamp_max_(vocab_size - 1).view(-1)


topk_topp_sampler.random_sample = _qaic_random_sample_cdf
