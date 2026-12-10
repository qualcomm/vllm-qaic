# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""v0.30 compatibility coverage for QAIC's separate draft runtime."""

from types import SimpleNamespace

import pytest
import vllm
from vllm.config.vllm import VllmConfig
from vllm_qaic.patch.patch_config import QaicVllmConfig


@pytest.mark.parametrize("is_aot", [True, False])
@pytest.mark.parametrize("method", ["dflash", "eagle", None])
def test_native_draft_guards_only_exempt_qaic_aot_dflash(monkeypatch, is_aot, method):
    features = [
        "mixed sliding/full dflash drafts",
        "adaptive draft verification",
        "dflash2 drafts",
        "prefill context parallel",
    ]
    monkeypatch.setattr(
        VllmConfig,
        "_get_v1_model_runner_unsupported_features",
        lambda self: list(features),
    )
    monkeypatch.setattr(
        vllm.platforms, "current_platform", SimpleNamespace(is_aot=is_aot)
    )
    config = object.__new__(QaicVllmConfig)
    config.speculative_config = (
        None if method is None else SimpleNamespace(method=method)
    )
    expected = (
        ["adaptive draft verification", "prefill context parallel"]
        if is_aot and method == "dflash"
        else features
    )
    assert config._get_v1_model_runner_unsupported_features() == expected
