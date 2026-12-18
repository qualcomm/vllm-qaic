# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

"""CPU tests for the AOT speculative-decoding platform config checks."""

from types import SimpleNamespace

import pytest
from vllm.config import CompilationMode

from vllm_qaic import platform as qaic_platform
from vllm_qaic.platform import QaicPlatform
from vllm_qaic.utils.qaic_utils import DFLASH_VLM_MODEL_TYPES

METHODS = ["ngram", "suffix", "draft_model", "dflash"]


def _vllm_config(method, async_scheduling, dynamic=False):
    speculative_config = SimpleNamespace(
        method=method, uses_dynamic_speculative_decoding=lambda: dynamic
    )
    return SimpleNamespace(
        speculative_config=speculative_config,
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
    )


@pytest.fixture
def warnings(monkeypatch):
    calls = []
    monkeypatch.setattr(
        qaic_platform.logger, "warning_once", lambda *a, **k: calls.append(a)
    )
    return calls


@pytest.mark.parametrize("method", METHODS)
def test_async_scheduling_falls_back_to_sync(method, warnings):
    # vLLM >= 0.30 resolves async_scheduling=None to True for draft_model and
    # dflash before the platform hook; the QAIC proposers require sync.
    config = _vllm_config(method, async_scheduling=True)
    QaicPlatform._check_aot_speculative_config(config)
    assert config.scheduler_config.async_scheduling is False
    assert len(warnings) == 1 and method in warnings[0]


@pytest.mark.parametrize("method", METHODS)
def test_sync_scheduling_is_unchanged(method, warnings):
    config = _vllm_config(method, async_scheduling=False)
    QaicPlatform._check_aot_speculative_config(config)
    assert config.scheduler_config.async_scheduling is False
    assert warnings == []


def test_dynamic_speculative_decoding_is_rejected():
    # The decode QPCs are compiled for a fixed num_speculative_tokens.
    config = _vllm_config("ngram", async_scheduling=False, dynamic=True)
    with pytest.raises(ValueError, match="Dynamic speculative decoding"):
        QaicPlatform._check_aot_speculative_config(config)


# --- Multimodal speculative-decoding gate in check_and_update_config ---

_VLM_TYPES = sorted(DFLASH_VLM_MODEL_TYPES)


def _multimodal_spd_config(method, model_type, async_scheduling):
    """Minimal AOT VllmConfig stand-in for a multimodal SpD target."""
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            method=method,
            uses_dynamic_speculative_decoding=lambda: False,
            max_num_new_slots_for_drafting=0,
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=async_scheduling,
            max_num_seqs=1,
            enable_chunked_prefill=True,
            max_num_batched_tokens=8192,
            max_num_scheduled_tokens=None,
            long_prefill_token_threshold=0,
        ),
        model_config=SimpleNamespace(
            is_multimodal_model=True,
            hf_config=SimpleNamespace(model_type=model_type),
            runner_type="generate",
            enforce_eager=False,
            max_model_len=4096,
        ),
        device_config=SimpleNamespace(device_type="qaic", device=None),
        parallel_config=SimpleNamespace(worker_cls="auto", world_size=1),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        additional_config={},
        kv_transfer_config=None,
        lora_config=None,
        cache_config=None,
    )


@pytest.fixture
def aot_platform(monkeypatch, warnings):
    monkeypatch.setattr(QaicPlatform, "is_aot", True)
    # Downstream multimodal setup is out of scope for the SpD gate.
    monkeypatch.setattr(
        QaicPlatform, "_configure_multimodal_model", classmethod(lambda *a: None)
    )
    return warnings


@pytest.mark.parametrize("method", ["draft_model", "ngram", "suffix"])
@pytest.mark.parametrize("model_type", _VLM_TYPES)
def test_multimodal_spd_rejects_non_dflash_methods(aot_platform, method, model_type):
    config = _multimodal_spd_config(method, model_type, async_scheduling=False)
    with pytest.raises(ValueError, match="supports DFlash with"):
        QaicPlatform.check_and_update_config(config)


@pytest.mark.parametrize("model_type", ["qwen2_5_vl", "llava", "gemma3", "mllama"])
def test_multimodal_dflash_rejects_unsupported_vlm_types(aot_platform, model_type):
    assert model_type not in DFLASH_VLM_MODEL_TYPES
    config = _multimodal_spd_config("dflash", model_type, async_scheduling=False)
    with pytest.raises(ValueError, match="supports DFlash with"):
        QaicPlatform.check_and_update_config(config)


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("model_type", _VLM_TYPES)
def test_multimodal_dflash_async_scheduling_is_auto_disabled(
    aot_platform, model_type, async_scheduling
):
    # vLLM >= 0.30 defaults async on for dflash; QAIC AOT corrects it instead
    # of rejecting the config, so passing async_scheduling=False is optional.
    config = _multimodal_spd_config("dflash", model_type, async_scheduling)
    QaicPlatform.check_and_update_config(config)
    assert config.scheduler_config.async_scheduling is False
    assert len(aot_platform) == int(async_scheduling)


@pytest.mark.parametrize("max_num_seqs", [1, 2])
@pytest.mark.parametrize("method", ["dflash", "ngram", None])
@pytest.mark.parametrize("threshold", [0, 64, 4096])
def test_dflash_prefill_chunks_are_capped_at_prefill_seq_len(
    aot_platform, method, max_num_seqs, threshold
):
    # DFlash reserves K draft slots per request on top of the prefill chunk;
    # the extra budget must not let one request exceed a prefill_seq_len chunk.
    model_type = "qwen3_vl" if method == "dflash" else "llama"
    config = _multimodal_spd_config(method, model_type, async_scheduling=False)
    if method == "dflash":
        config.speculative_config.max_num_new_slots_for_drafting = 15
    else:
        config.model_config.is_multimodal_model = False
    if method is None:
        config.speculative_config = None
    config.scheduler_config.max_num_seqs = max_num_seqs
    config.scheduler_config.long_prefill_token_threshold = threshold
    QaicPlatform.check_and_update_config(config)
    scheduler = config.scheduler_config
    if method == "dflash":
        assert scheduler.max_num_batched_tokens == max_num_seqs * (128 + 15)
        assert scheduler.long_prefill_token_threshold == min(threshold or 128, 128)
    else:
        assert scheduler.max_num_batched_tokens == max_num_seqs * 128
        assert scheduler.long_prefill_token_threshold == threshold


def _dflash_threshold_config(threshold, enable_chunked_prefill=True):
    config = _multimodal_spd_config("dflash", "qwen3_vl", async_scheduling=False)
    config.speculative_config.max_num_new_slots_for_drafting = 15
    config.scheduler_config.enable_chunked_prefill = enable_chunked_prefill
    config.scheduler_config.long_prefill_token_threshold = threshold
    return config


def test_dflash_threshold_untouched_without_chunked_prefill(aot_platform):
    # Without chunked prefill a prompt is scheduled whole; a 128 threshold
    # would force partial prefills the user disabled.
    config = _dflash_threshold_config(0, enable_chunked_prefill=False)
    config.model_config.is_multimodal_model = False  # VLMs require chunking
    QaicPlatform.check_and_update_config(config)
    assert config.scheduler_config.long_prefill_token_threshold == 0


@pytest.mark.parametrize("threshold", [1, 15])
def test_dflash_rejects_threshold_below_verify_width(aot_platform, threshold):
    # The threshold also caps decode requests, which need 1 + K tokens.
    config = _dflash_threshold_config(threshold)
    with pytest.raises(ValueError, match="long_prefill_token_threshold >= 16"):
        QaicPlatform.check_and_update_config(config)


def test_dflash_warns_when_capping_user_threshold(aot_platform, caplog):
    config = _dflash_threshold_config(4096)
    with caplog.at_level("WARNING"):
        QaicPlatform.check_and_update_config(config)
    assert config.scheduler_config.long_prefill_token_threshold == 128
    assert "caps long_prefill_token_threshold 4096 -> 128" in caplog.text
