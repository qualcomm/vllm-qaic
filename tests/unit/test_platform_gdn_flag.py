# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

"""CPU tests for the VLLM_QAIC_TRITON_GDN gate on the Hexagon GDN model."""

import importlib.util

import pytest
from vllm.model_executor.models import ModelRegistry

from vllm_qaic.platform import QaicPlatform

_QAIC_GDN_MODEL = "vllm_qaic.ops.gdn_qaic:QaicQwen3_5MoeForConditionalGeneration"


@pytest.fixture
def registered(monkeypatch):
    calls = []
    monkeypatch.setattr(
        ModelRegistry, "register_model", lambda *args: calls.append(args)
    )
    return calls


def test_hexagon_gdn_model_registered_by_default(monkeypatch, registered):
    monkeypatch.setenv("VLLM_QAIC_TRITON_GDN", "0")
    QaicPlatform._register_qaic_gdn_model()
    assert registered == [("Qwen3_5MoeForConditionalGeneration", _QAIC_GDN_MODEL)]


def test_triton_gdn_flag_keeps_upstream_model(monkeypatch, registered):
    monkeypatch.setenv("VLLM_QAIC_TRITON_GDN", "1")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    QaicPlatform._register_qaic_gdn_model()
    assert registered == []


def test_triton_gdn_flag_without_triton_raises(monkeypatch, registered):
    monkeypatch.setenv("VLLM_QAIC_TRITON_GDN", "1")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="VLLM_QAIC_TRITON_GDN"):
        QaicPlatform._register_qaic_gdn_model()
    assert registered == []
