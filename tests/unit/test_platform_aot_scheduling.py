# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

"""Host checks for AOT scheduling budgets and encoder-decoder constraints."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.config import CompilationMode

from vllm_qaic.platform import QaicPlatform
import vllm_qaic.platform as platform


def make_config(
    model_type="cohere_asr",
    budget=3504,
    max_model_len=512,
    max_num_seqs=1,
    chunked=False,
    prefill_seq_len=None,
    source_positions=None,
    threshold=0,
):
    hf_config = SimpleNamespace(model_type=model_type)
    if source_positions is not None:
        hf_config.max_source_positions = source_positions
    overrides = {}
    if prefill_seq_len is not None:
        overrides["prefill_seq_len"] = prefill_seq_len
    return SimpleNamespace(
        additional_config={"override_qaic_config": overrides},
        device_config=SimpleNamespace(device=None, device_type="cpu"),
        parallel_config=SimpleNamespace(worker_cls="already_selected", world_size=1),
        model_config=SimpleNamespace(
            hf_config=hf_config,
            max_model_len=max_model_len,
            is_multimodal_model=model_type != "causal",
            enforce_eager=False,
            runner_type="generate",
        ),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=budget,
            max_num_encoder_input_tokens=budget,
            encoder_cache_size=budget,
            max_num_scheduled_tokens=budget,
            max_num_seqs=max_num_seqs,
            enable_chunked_prefill=chunked,
            async_scheduling=False,
            long_prefill_token_threshold=threshold,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False,
            block_size=16,
        ),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )


@pytest.fixture(autouse=True)
def scheduling_only(monkeypatch):
    monkeypatch.setattr(QaicPlatform, "is_aot", True)
    # Processor registration is tested separately. Keep these host checks on
    # scheduling without loading processors, checkpoints or device runtimes.
    monkeypatch.setattr(QaicPlatform, "_configure_multimodal_model", lambda *args: None)
    monkeypatch.setenv("VLLM_DISABLE_LD_PRELOAD_OPT", "1")


@pytest.mark.parametrize("budget,max_model_len", [(3504, 512), (7008, 1024)])
@pytest.mark.parametrize("prefill_seq_len", [None, 1, 128])
@pytest.mark.parametrize("threshold", [0, 512])
def test_encoder_decoder_preserves_configured_budget(
    budget, max_model_len, prefill_seq_len, threshold
):
    config = make_config(
        budget=budget,
        max_model_len=max_model_len,
        prefill_seq_len=prefill_seq_len,
        threshold=threshold,
    )
    overrides_before = dict(config.additional_config["override_qaic_config"])

    QaicPlatform.check_and_update_config(config)

    scheduler = config.scheduler_config
    assert scheduler.max_num_batched_tokens == budget
    assert scheduler.max_num_encoder_input_tokens == budget
    assert scheduler.encoder_cache_size == budget
    assert scheduler.enable_chunked_prefill is False
    assert config.additional_config["override_qaic_config"] == overrides_before
    assert scheduler.max_num_scheduled_tokens is None


def test_platform_does_not_duplicate_upstream_chunked_prefill_validation():
    # This artificial flag normally gets disabled by vLLM before platform setup.
    # The plugin should not duplicate that upstream validation with an assert.
    config = make_config(chunked=True)
    QaicPlatform.check_and_update_config(config)
    assert config.scheduler_config.enable_chunked_prefill is True
    assert config.scheduler_config.max_num_batched_tokens == 3504


@pytest.mark.parametrize(
    "source_positions,override_positions,expected",
    [
        (438, None, 3504),
        (512, None, 4096),
        (438, 256, 2048),
        (None, None, 5000),
    ],
)
def test_cohere_fresh_compile_capacity_matches_encoder_shape(
    monkeypatch, source_positions, override_positions, expected
):
    monkeypatch.delenv("VLLM_QAIC_QPC_PATH", raising=False)
    config = make_config(source_positions=source_positions)
    config.model_config.hf_config.encoder = {"subsampling_factor": 8}
    config.model_config.hf_config.encoder_config = SimpleNamespace(
        max_position_embeddings=5000
    )
    mm_config = SimpleNamespace(mm_processor_kwargs=None)
    config.model_config.get_multimodal_config = lambda: mm_config
    overrides = (
        {} if override_positions is None else {"encoder_ctx_len": override_positions}
    )
    QaicPlatform._apply_cohere_asr_config(config.model_config, overrides)
    assert mm_config.mm_processor_kwargs == {"_qaic_max_feature_frames": expected}
    assert config.scheduler_config.max_num_batched_tokens == 3504


def test_cohere_existing_qpc_capacity_overrides_configured_shape(monkeypatch):
    monkeypatch.setenv("VLLM_QAIC_QPC_PATH", "/unused-env-qpc")
    capacity = Mock(return_value=2048)
    monkeypatch.setattr(platform, "_get_qpc_audio_feature_capacity", capacity)
    config = make_config(source_positions=512)
    mm_config = SimpleNamespace(mm_processor_kwargs={"normalize": True})
    config.model_config.get_multimodal_config = lambda: mm_config
    QaicPlatform._apply_cohere_asr_config(
        config.model_config, {"qpc_path": "/actual-qpc"}
    )
    capacity.assert_called_once_with("/actual-qpc")
    assert mm_config.mm_processor_kwargs == {
        "normalize": True,
        "_qaic_max_feature_frames": 2048,
    }


def test_cohere_existing_qpc_environment_path_is_supported(monkeypatch):
    monkeypatch.setenv("VLLM_QAIC_QPC_PATH", "/env-qpc")
    capacity = Mock(return_value=3504)
    monkeypatch.setattr(platform, "_get_qpc_audio_feature_capacity", capacity)
    config = make_config()
    mm_config = SimpleNamespace(mm_processor_kwargs=None)
    config.model_config.get_multimodal_config = lambda: mm_config
    QaicPlatform._apply_cohere_asr_config(config.model_config, {})
    capacity.assert_called_once_with("/env-qpc")
    assert mm_config.mm_processor_kwargs == {"_qaic_max_feature_frames": 3504}


def test_existing_qpc_capacity_reads_encoder_specialization_without_device(monkeypatch):
    from vllm_qaic.model_loader.qaic_session_np import aicapi

    descriptor = aicapi.IoDesc()
    descriptor.selected_set.bindings.add(
        name="input_features", index=0, dims=[1, 128, 1]
    )
    for width in (1, 3504):
        descriptor.allowed_shapes.add().shapes.add(dims=[1, 128, width])
    qpc = SimpleNamespace(
        getIoDescriptor=Mock(
            return_value=(
                platform.qaicrt.QStatus.QS_SUCCESS,
                descriptor.SerializeToString(),
            )
        )
    )
    load = Mock(return_value=qpc)
    context = Mock(
        side_effect=AssertionError("Descriptor parsing must not allocate devices")
    )
    monkeypatch.setattr(platform.qaicrt, "Qpc", load)
    monkeypatch.setattr(platform.qaicrt, "Context", context)
    platform._get_qpc_audio_feature_capacity.cache_clear()
    try:
        assert platform._get_qpc_audio_feature_capacity("/metadata-only-qpc") == 3504
        assert platform._get_qpc_audio_feature_capacity("/metadata-only-qpc") == 3504
        load.assert_called_once_with("/metadata-only-qpc")
        context.assert_not_called()
    finally:
        platform._get_qpc_audio_feature_capacity.cache_clear()


def test_repeated_platform_check_preserves_encoder_budget():
    config = make_config(prefill_seq_len=1)
    for _ in range(2):
        QaicPlatform.check_and_update_config(config)
        assert config.scheduler_config.max_num_batched_tokens == 3504
        assert config.scheduler_config.max_num_encoder_input_tokens == 3504
        assert config.scheduler_config.encoder_cache_size == 3504
        assert config.additional_config["override_qaic_config"]["prefill_seq_len"] == 1


@pytest.mark.parametrize("source_positions", [438, 876])
def test_encoder_positions_do_not_replace_configured_scheduling_budget(
    source_positions,
):
    config = make_config(source_positions=source_positions)
    QaicPlatform.check_and_update_config(config)
    assert config.scheduler_config.max_num_batched_tokens == 3504


@pytest.mark.parametrize("source_positions,expected", [(None, 1500), (438, 438)])
def test_whisper_keeps_existing_source_position_budget(source_positions, expected):
    config = make_config(model_type="whisper", source_positions=source_positions)
    QaicPlatform.check_and_update_config(config)
    assert config.scheduler_config.max_num_batched_tokens == expected
    assert config.scheduler_config.max_num_scheduled_tokens is None


@pytest.mark.parametrize("model_type", ["causal", "vlm"])
@pytest.mark.parametrize("prefill_seq_len,expected", [(None, 128), (64, 64)])
def test_other_models_keep_existing_chunked_budget(
    model_type, prefill_seq_len, expected
):
    config = make_config(
        model_type=model_type, chunked=True, prefill_seq_len=prefill_seq_len
    )
    QaicPlatform.check_and_update_config(config)
    assert config.scheduler_config.max_num_batched_tokens == expected
    assert (
        config.additional_config["override_qaic_config"]["prefill_seq_len"] == expected
    )


@pytest.mark.parametrize("model_type", ["causal", "vlm"])
@pytest.mark.parametrize(
    "budget,max_num_seqs,prefill_seq_len,expected",
    [(64, 1, None, 64), (3504, 4, None, 512), (3504, 4, [64, 128], 512)],
)
def test_other_models_keep_existing_budget_cap_and_batch_scaling(
    model_type, budget, max_num_seqs, prefill_seq_len, expected
):
    config = make_config(
        model_type=model_type,
        budget=budget,
        max_num_seqs=max_num_seqs,
        chunked=True,
        prefill_seq_len=prefill_seq_len,
    )
    QaicPlatform.check_and_update_config(config)
    assert config.scheduler_config.max_num_batched_tokens == expected


def test_decoder_only_unchunked_budget_still_fits_full_context():
    config = make_config(model_type="causal", chunked=False)
    QaicPlatform.check_and_update_config(config)
    assert config.scheduler_config.max_num_batched_tokens == 512
    assert config.additional_config["override_qaic_config"]["prefill_seq_len"] == 128


def test_other_multimodal_models_still_require_chunked_prefill():
    config = make_config(model_type="vlm", chunked=False)
    with pytest.raises(
        AssertionError, match="multimodal models require chunked prefill"
    ):
        QaicPlatform.check_and_update_config(config)
