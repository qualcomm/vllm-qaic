# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""How the AoT loader checks device_group against QAIC_VISIBLE_DEVICES.

qaicrt renumbers the devices in QAIC_VISIBLE_DEVICES from 0, so device_group
(from additional_config, VLLM_QAIC_QID or VLLM_QAIC_SPEC_*_QID) must index
into that list. QAIC_VISIBLE_DEVICES is only checked against; it never sets
device_group or num_devices.
"""

import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import vllm_qaic.model_loader.qaic as qaic_model_loader


def _vllm_config(additional_config=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            quantization=None,
            max_model_len=128,
            runner_type="generate",
            is_multimodal_model=False,
            hf_config=SimpleNamespace(num_attention_heads=32, num_key_value_heads=8),
        ),
        cache_config=SimpleNamespace(
            cache_dtype="auto", num_cpu_blocks=1, enable_prefix_caching=False
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        additional_config=additional_config or {},
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
    )


def _compile_config(vllm_config, device_config, model_type="default"):
    """Run _get_qaic_compile_config with a fake qaicrt.

    device_config stands in for the env-var table (QAIC_DEVICE_CONFIG), which
    qaic.py reads from VLLM_QAIC_QID etc. once, at import.
    """
    qaicrt = types.ModuleType("qaicrt")
    qaicrt.QStatus = SimpleNamespace(QS_SUCCESS=0)

    class FakeUtil:
        def getResourceInfo(self, _qid):
            return qaicrt.QStatus.QS_SUCCESS, SimpleNamespace(nspTotal=16)

    qaicrt.Util = FakeUtil
    table = {"default": {}, "target": {}, "draft": {}, **device_config}
    with (
        patch.dict("sys.modules", {"qaicrt": qaicrt}),
        patch.object(qaic_model_loader, "QAIC_DEVICE_CONFIG", table),
    ):
        return qaic_model_loader._get_qaic_compile_config(vllm_config, model_type)


def test_env_qid_overrides_additional_config_within_visible(monkeypatch):
    monkeypatch.setenv("QAIC_VISIBLE_DEVICES", "4,5,6")
    cfg = _compile_config(
        _vllm_config({"device_group": [0]}),
        {"default": {"device_group": "1,2"}},  # VLLM_QAIC_QID=1,2
    )
    assert cfg.device_group == [1, 2]
    assert cfg.cfg["num_devices"] == 2


def test_device_group_outside_visible_devices_raises(monkeypatch):
    monkeypatch.setenv("QAIC_VISIBLE_DEVICES", "4,5,6")
    with pytest.raises(ValueError, match=r"QIDs \[3\] outside the 3 devices"):
        _compile_config(_vllm_config({"device_group": [0, 3]}), {})


def test_device_group_used_as_is_without_visible_devices(monkeypatch):
    monkeypatch.delenv("QAIC_VISIBLE_DEVICES", raising=False)
    cfg = _compile_config(_vllm_config({"device_group": [9]}), {})
    assert cfg.device_group == [9]
    assert cfg.cfg["num_devices"] == 1


def test_visible_devices_alone_leaves_device_group_unset(monkeypatch):
    monkeypatch.setenv("QAIC_VISIBLE_DEVICES", "4,5,6")
    cfg = _compile_config(_vllm_config(), {})
    assert cfg.device_group is None
    assert cfg.cfg["num_devices"] == 1


def test_no_device_group_and_no_visible_devices_leaves_it_unset(monkeypatch):
    monkeypatch.delenv("QAIC_VISIBLE_DEVICES", raising=False)
    cfg = _compile_config(_vllm_config(), {})
    assert cfg.device_group is None
    assert cfg.cfg["num_devices"] == 1


def test_spec_target_qid_outside_visible_devices_raises(monkeypatch):
    monkeypatch.setenv("QAIC_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match=r"QIDs \[5\]"):
        _compile_config(
            _vllm_config(),
            {"target": {"device_group": "5"}},  # VLLM_QAIC_SPEC_TARGET_QID=5
            model_type="target",
        )
