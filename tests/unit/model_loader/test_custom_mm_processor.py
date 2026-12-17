# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Processor interface and model-registration regressions, without QPC execution."""

from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import regex as re
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.processors import TemplateProcessing
from transformers import PretrainedConfig, PreTrainedTokenizerFast
from transformers.models.cohere_asr import CohereAsrFeatureExtractor
from transformers.models.whisper import WhisperFeatureExtractor
from vllm.config.multimodal import MultiModalConfig
from vllm.multimodal.processing import InputProcessingContext

import vllm_qaic.model_loader.qaic_custom_mm_processor as processors


@pytest.fixture
def tokenizer():
    backend = Tokenizer(
        WordLevel(
            {"<unk>": 0, "</s>": 1, "<|startoftranscript|>": 2}, unk_token="<unk>"
        )
    )
    backend.post_processor = TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="</s>",
        additional_special_tokens=["<|startoftranscript|>"],
    )


@pytest.fixture
def native_extractor():
    return CohereAsrFeatureExtractor(feature_size=128)


@pytest.fixture
def processing_info(tmp_path, tokenizer, native_extractor):
    # Exercise real native save/load and ProcessorMixin validation offline.
    native_extractor.save_pretrained(tmp_path)
    mm_config = MultiModalConfig(mm_device_do_normalize=False)
    config = SimpleNamespace(
        model=str(tmp_path),
        revision="test-revision",
        dtype=torch.float16,
        hf_config=PretrainedConfig(
            max_audio_clip_s=35.0,
            encoder={"subsampling_factor": 8},
            encoder_config=PretrainedConfig(max_position_embeddings=5000),
            preprocessor={"dither": 1e-5},
        ),
        get_multimodal_config=lambda: mm_config,
    )
    ctx = InputProcessingContext(model_config=config, tokenizer=tokenizer)
    return processors.QaicCohereASRProcessingInfo(ctx)


def waveform(num_samples, sampling_rate):
    time = np.arange(num_samples, dtype=np.float32) / sampling_rate
    return (0.2 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)


@pytest.mark.torchaudio_installed
def test_cohere_native_processor_rejects_wrong_sample_rate(processing_info):
    processor = processing_info.get_hf_processor()
    with pytest.raises(ValueError, match="sampling rate"):
        processor(audio=[np.zeros(16000, dtype=np.float32)], sampling_rate=8000)


@pytest.mark.torchaudio_installed
def test_cohere_native_processor_owns_feature_validity(processing_info):
    processor = processing_info.get_hf_processor()
    output = processor(
        audio=[waveform(16000, 16000)], sampling_rate=16000, return_tensors="pt"
    )
    assert output.input_features.shape[:2] == (1, 128)
    assert output.length.dtype == torch.int64
    assert output.length.shape == (1,)
    assert 0 < output.length.item() <= output.input_features.shape[-1]
    assert torch.count_nonzero(output.input_features[..., output.length.item() :]) == 0


@pytest.mark.parametrize("valid_frames", [100, 126, 127, 128, 3499])
@pytest.mark.parametrize("extra_samples", [0, 159])
@pytest.mark.torchaudio_installed
def test_cohere_native_values_lengths_and_token_budget(
    processing_info, native_extractor, valid_frames, extra_samples
):
    extractor = processing_info.get_feature_extractor()
    audio = waveform(
        valid_frames * extractor.hop_length + extra_samples, extractor.sampling_rate
    )
    original_audio = audio.copy()
    native = native_extractor(
        audio, sampling_rate=extractor.sampling_rate, return_tensors="pt"
    )
    output = processing_info.ctx.call_hf_processor(
        processing_info.get_hf_processor(),
        {"audio": [audio], "text": "<|startoftranscript|>"},
        {"sampling_rate": extractor.sampling_rate, "add_special_tokens": False},
    )
    assert output.input_features.shape == (1, 128, valid_frames + 1)
    assert output.input_features.dtype == torch.float16
    assert output.length.dtype == torch.int64
    assert torch.equal(
        output.input_features, native.input_features.swapaxes(1, 2).to(torch.float16)
    )
    assert torch.equal(output.length, native.attention_mask.sum(-1))
    assert extractor.get_seq_len(len(audio)).item() == output.length.item()
    assert processing_info.get_num_audio_tokens(len(audio)) == (valid_frames + 7) // 8
    assert set(output) == {"input_features", "length", "input_ids"}
    np.testing.assert_array_equal(audio, original_audio)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.torchaudio_installed
def test_cohere_context_applies_floating_dtype_only(processing_info, dtype):
    processing_info.ctx.model_config.dtype = dtype
    extractor = processing_info.get_feature_extractor()
    output = processing_info.ctx.call_hf_processor(
        processing_info.get_hf_processor(),
        {"audio": [waveform(16000, extractor.sampling_rate)]},
        {"sampling_rate": extractor.sampling_rate},
    )
    assert output.input_features.dtype == dtype
    assert output.length.dtype == torch.int64


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize("request_override", [None, False, True])
@pytest.mark.torchaudio_installed
def test_cohere_request_text_kwargs_override_config(
    processing_info, configured, request_override
):
    mm_config = processing_info.ctx.model_config.get_multimodal_config()
    mm_config.mm_processor_kwargs = {"add_special_tokens": configured}
    kwargs = (
        {} if request_override is None else {"add_special_tokens": request_override}
    )
    original_kwargs = kwargs.copy()
    processor = processing_info.get_hf_processor(**kwargs)
    output = processing_info.ctx.call_hf_processor(
        processor, {"text": "<|startoftranscript|>"}, kwargs
    )
    expected = processing_info.ctx.tokenizer(
        "<|startoftranscript|>",
        return_tensors="pt",
        add_special_tokens=(
            configured if request_override is None else request_override
        ),
    )
    assert torch.equal(output.input_ids, expected.input_ids)
    assert set(output) == {"input_ids"}
    assert kwargs == original_kwargs
    assert processing_info.get_hf_processor() is processor


@pytest.mark.torchaudio_installed
def test_cohere_processor_is_cached_per_processing_info(processing_info):
    from vllm.transformers_utils.processors.cohere_asr import CohereASRProcessor

    processor = processing_info.get_hf_processor()
    assert isinstance(processor, CohereASRProcessor)
    assert processor.tokenizer is processing_info.ctx.tokenizer
    assert processing_info.get_feature_extractor() is processor.feature_extractor
    other_info = processors.QaicCohereASRProcessingInfo(processing_info.ctx)
    assert other_info.get_hf_processor() is not processor
    assert other_info.get_feature_extractor() is not processor.feature_extractor
    assert other_info.get_hf_processor().tokenizer is processor.tokenizer


@pytest.mark.torchaudio_installed
def test_cohere_loader_preserves_model_and_revision(processing_info, monkeypatch):
    extractor = processors.QaicCohereASRFeatureExtractor(feature_size=128)
    load = Mock(return_value=extractor)
    monkeypatch.setattr(
        processors.QaicCohereASRFeatureExtractor, "from_pretrained", load
    )
    config = processing_info.ctx.model_config
    config.hf_config.max_audio_clip_s = 20.0
    processing_info.get_hf_processor()
    processing_info.get_hf_processor()
    load.assert_called_once_with(
        config.model, revision=config.revision, trust_remote_code=False
    )
    assert extractor.max_duration == 20.0


@pytest.mark.torchaudio_installed
def test_cohere_real_processor_constructor_rejects_non_extractor(tokenizer):
    with pytest.raises(TypeError):
        processors.QaicCohereASRProcessor(object(), tokenizer, max_feature_frames=3504)


@pytest.mark.parametrize("feature_capacity", [256, 512, 2048])
@pytest.mark.parametrize("return_tensors", ["pt", "np"])
@pytest.mark.torchaudio_installed
def test_cohere_processor_rejects_overflow_before_worker_execution(
    processing_info, feature_capacity, return_tensors
):
    config = processing_info.ctx.model_config
    config.hf_config.max_source_positions = feature_capacity // 8
    processor = processing_info.get_hf_processor()
    shared_processor = make_shared_processor(processing_info)
    assert processor.max_feature_frames == feature_capacity
    extractor = processor.feature_extractor
    exact = waveform(
        (feature_capacity - 1) * extractor.hop_length, extractor.sampling_rate
    )
    output = shared_processor._apply_hf_processor_main(
        BoundaryItems(audio=AudioBoundaryItems(audio=exact)),
        {"return_tensors": return_tensors},
    )
    assert output.input_features.shape == (1, 128, feature_capacity)
    overflow = waveform(
        feature_capacity * extractor.hop_length, extractor.sampling_rate
    )
    with pytest.raises(
        ValueError, match=f"Audio has {feature_capacity + 1} feature frames"
    ) as error:
        shared_processor._apply_hf_processor_main(
            BoundaryItems(audio=AudioBoundaryItems(audio=overflow)),
            {"return_tensors": return_tensors},
        )
    assert f"supports at most {feature_capacity}" in str(error.value)
    assert "Split audio" in str(error.value)
    assert "larger encoder context" in str(error.value)


@pytest.mark.torchaudio_installed
def test_cohere_processor_uses_startup_qpc_capacity_not_request_override(
    processing_info,
):
    config = processing_info.ctx.model_config
    config.hf_config.max_source_positions = 438
    config.get_multimodal_config().mm_processor_kwargs = {
        "_qaic_max_feature_frames": 256
    }
    processor = processing_info.get_hf_processor()
    assert processor.max_feature_frames == 256
    extractor = processor.feature_extractor
    audio = waveform(256 * extractor.hop_length, extractor.sampling_rate)
    with pytest.raises(ValueError, match="supports at most 256"):
        make_shared_processor(processing_info)._apply_hf_processor_main(
            BoundaryItems(audio=AudioBoundaryItems(audio=audio)),
            {"_qaic_max_feature_frames": 4096},
        )
    assert processor.max_feature_frames == 256


@pytest.mark.parametrize("feature_capacity", [256, 512, 3504, 4096])
@pytest.mark.torchaudio_installed
def test_cohere_upstream_dummy_audio_fits_qpc_without_changing_native_chunking(
    processing_info, feature_capacity
):
    config = processing_info.ctx.model_config
    config.get_multimodal_config().mm_processor_kwargs = {
        "_qaic_max_feature_frames": feature_capacity
    }
    processor = processing_info.get_hf_processor()
    extractor = processor.feature_extractor
    assert extractor.max_audio_clip_s == config.hf_config.max_audio_clip_s == 35.0
    dummy = processors.QaicCohereASRDummyInputsBuilder(processing_info)
    data = dummy.get_dummy_mm_data(1, {"audio": 1}, {})
    output = processor(audio=data["audio"], sampling_rate=16000, return_tensors="pt")
    assert output.input_features.shape[-1] <= feature_capacity
    assert extractor.max_duration <= 35.0
    assert extractor.max_audio_clip_s == 35.0


def test_cohere_serving_example_matches_encoder_subsampling():
    document = (
        Path(__file__).parents[3] / "docs/docs/user_guide/features/encoder_decoder.md"
    )
    section = document.read_text().split("## Cohere ASR", 1)[1]
    source_positions = re.search(r'max_source_positions":(\d+)', section)
    scheduling_budget = re.search(r"--max-num-batched-tokens (\d+)", section)
    assert source_positions is not None and scheduling_budget is not None
    positions = int(source_positions.group(1))
    frames = int(scheduling_budget.group(1))
    config = PretrainedConfig(
        encoder={"subsampling_factor": 8}, max_source_positions=positions
    )
    assert processors._get_cohere_asr_feature_capacity(config) == frames == 3504
    assert "3504 = 8 * 438" in section
    assert "max_source_positions=512" in section
    assert "--max-num-batched-tokens 4096" in section


@pytest.mark.torchaudio_installed
def test_cohere_feature_accessor_rejects_other_model_extractor(processing_info):
    # Transformers 5.19 checks the modality base type, not the architecture.
    processor = processing_info.get_hf_processor()
    processor.feature_extractor = WhisperFeatureExtractor()
    with pytest.raises(AssertionError):
        processing_info.get_feature_extractor()


class AudioBoundaryItems:
    """Supplied item boundary for testing shared processing, not audio parsing."""

    def __init__(self, audio=None, passthrough=None):
        self.audio = audio
        self.passthrough = passthrough or {}

    def get_processor_data(self):
        return {"audios": [self.audio]} if self.audio is not None else {}

    def get_passthrough_data(self):
        return self.passthrough


class BoundaryItems(dict):
    def select(self, modalities):
        return BoundaryItems(
            {key: value for key, value in self.items() if key in modalities}
        )

    def get_all_counts(self):
        return dict.fromkeys(self, 1)


def make_shared_processor(processing_info):
    dummy = processors.QaicCohereASRDummyInputsBuilder(processing_info)
    return processors.QaicCohereASRMultiModalProcessor(processing_info, dummy)


@pytest.mark.torchaudio_installed
def test_cohere_inherited_processing_preserves_native_audio(processing_info):
    processor = make_shared_processor(processing_info)
    audio = waveform(16000, processing_info.get_feature_extractor().sampling_rate)
    output = processor._apply_hf_processor_main(
        BoundaryItems(audio=AudioBoundaryItems(audio)), {"add_special_tokens": False}
    )
    native = processing_info.get_feature_extractor()(
        audio, sampling_rate=16000, return_tensors="pt"
    )
    assert torch.equal(
        output.input_features, native.input_features.swapaxes(1, 2).to(torch.float16)
    )
    assert torch.equal(output.length, native.attention_mask.sum(-1))
    assert output.input_ids.tolist() == [[2]]


@pytest.mark.parametrize("passthrough_only", [False, True])
@pytest.mark.torchaudio_installed
def test_cohere_inherited_processing_preserves_empty_and_passthrough(
    processing_info, passthrough_only
):
    processor = make_shared_processor(processing_info)
    sentinel = torch.tensor([17])
    items = (
        BoundaryItems(audio=AudioBoundaryItems(passthrough={"length": sentinel}))
        if passthrough_only
        else BoundaryItems()
    )
    output = processor._apply_hf_processor_main(items, {})
    if passthrough_only:
        assert output.length is sentinel
    else:
        assert not output


@pytest.mark.torchaudio_installed
def test_cohere_inherited_dummy_uses_native_duration(processing_info, monkeypatch):
    dummy = processors.CohereASRDummyInputsBuilder(processing_info)
    audios = Mock(return_value="dummy-audio-boundary")
    monkeypatch.setattr(dummy, "_get_dummy_audios", audios)
    output = dummy.get_dummy_mm_data(1, {"audio": 1}, {})
    assert output == {"audio": "dummy-audio-boundary"}
    extractor = processing_info.get_feature_extractor()
    audios.assert_called_once_with(
        length=extractor.max_duration * extractor.sampling_rate, num_audios=1
    )


@pytest.mark.torchaudio_installed
def test_cohere_empty_processor_input_is_empty(processing_info):
    assert not processing_info.ctx.call_hf_processor(
        processing_info.get_hf_processor(), {}
    )


@pytest.mark.parametrize("return_tensors", ["pt", "np"])
@pytest.mark.torchaudio_installed
def test_cohere_direct_processor_preserves_tensor_format(
    processing_info, return_tensors
):
    extractor = processing_info.get_feature_extractor()
    audio = waveform(16000, extractor.sampling_rate)
    native = extractor(
        audio, sampling_rate=extractor.sampling_rate, return_tensors=return_tensors
    )
    output = processing_info.get_hf_processor()(
        audio=[audio],
        sampling_rate=extractor.sampling_rate,
        return_tensors=return_tensors,
    )
    expected = native.input_features.swapaxes(1, 2)
    if return_tensors == "pt":
        assert torch.equal(output.input_features, expected)
        assert torch.equal(output.length, native.attention_mask.sum(-1))
    else:
        np.testing.assert_array_equal(output.input_features, expected)
        np.testing.assert_array_equal(output.length, native.attention_mask.sum(-1))


@pytest.mark.torchaudio_installed
def test_cohere_default_normalization_hints_preserve_native_features(processing_info):
    mm_config = processing_info.ctx.model_config.get_multimodal_config()
    mm_config.mm_device_do_normalize = True
    extractor = processing_info.get_feature_extractor()
    audio = waveform(16000, extractor.sampling_rate)
    native = extractor(
        audio, sampling_rate=extractor.sampling_rate, return_tensors="pt"
    )
    output = processing_info.ctx.call_hf_processor(
        processing_info.get_hf_processor(),
        {
            "audio": [audio],
            "text": "<|startoftranscript|>",
        },
        {"sampling_rate": extractor.sampling_rate},
    )
    assert output.input_features.shape == (1, 128, 101)
    assert output.length.item() == 100
    assert torch.equal(
        output.input_features, native.input_features.swapaxes(1, 2).to(torch.float16)
    )


@pytest.mark.torchaudio_installed
def test_cohere_mismatched_sampling_rate_is_not_silently_accepted(processing_info):
    with pytest.raises(ValueError, match="sampling rate"):
        processing_info.get_hf_processor()(
            audio=[np.zeros(16000, dtype=np.float32)],
            sampling_rate=8000,
            return_tensors="pt",
        )


@pytest.mark.torchaudio_installed
def test_cohere_native_multichunk_audio_is_rejected(processing_info):
    extractor = processing_info.get_feature_extractor()
    audio = waveform(36 * extractor.sampling_rate, extractor.sampling_rate)
    native = extractor(
        audio, sampling_rate=extractor.sampling_rate, return_tensors="pt"
    )
    assert native.input_features.shape[0] > 1
    with pytest.raises(ValueError, match="one audio chunk per request"):
        processing_info.get_hf_processor()(
            audio=[audio], sampling_rate=extractor.sampling_rate, return_tensors="pt"
        )


@pytest.mark.parametrize(
    "model_type,processor_name,info_name,dummy_name,model_name",
    [
        pytest.param(
            "cohere_asr",
            "QaicCohereASRMultiModalProcessor",
            "QaicCohereASRProcessingInfo",
            "QaicCohereASRDummyInputsBuilder",
            "CohereAsrForConditionalGeneration",
            marks=pytest.mark.torchaudio_installed,
        ),
        (
            "qwen2_5_vl",
            "QaicQwen2_5_VLMultiModalProcessor",
            "QaicQwen2_5_VLProcessingInfo",
            "Qwen2_5_VLDummyInputsBuilder",
            "Qwen2_5_VLForConditionalGeneration",
        ),
        (
            "qwen3_vl",
            "QaicQwen3VLMultiModalProcessor",
            "QaicQwen3VLProcessingInfo",
            "Qwen3VLDummyInputsBuilder",
            "Qwen3VLForConditionalGeneration",
        ),
        (
            "qwen3_vl_moe",
            "QaicQwen3VLMultiModalProcessor",
            "QaicQwen3VLMoeProcessingInfo",
            "Qwen3VLDummyInputsBuilder",
            "Qwen3VLMoeForConditionalGeneration",
        ),
        (
            "qwen3_5",
            "QaicQwen3VLMultiModalProcessor",
            "QaicQwen3_5ProcessingInfo",
            "Qwen3VLDummyInputsBuilder",
            "Qwen3_5ForConditionalGeneration",
        ),
        (
            "qwen3_5_moe",
            "QaicQwen3VLMultiModalProcessor",
            "QaicQwen3_5MoeProcessingInfo",
            "Qwen3VLDummyInputsBuilder",
            "Qwen3_5MoeForConditionalGeneration",
        ),
        (
            "gemma3",
            "QaicGemma3MultiModalProcessor",
            "Gemma3ProcessingInfo",
            "Gemma3DummyInputsBuilder",
            "Gemma3ForConditionalGeneration",
        ),
        (
            "gemma4",
            "QaicGemma4MultiModalProcessor",
            "Gemma4ProcessingInfo",
            "Gemma4DummyInputsBuilder",
            "Gemma4ForConditionalGeneration",
        ),
    ],
)
def test_custom_processor_registration_stays_model_scoped(
    monkeypatch, model_type, processor_name, info_name, dummy_name, model_name
):
    register = Mock(return_value=Mock())
    monkeypatch.setattr(processors.MULTIMODAL_REGISTRY, "register_processor", register)
    processors.register_qaic_custom_mm_processor(model_type)
    expected = getattr(processors, processor_name)
    register.assert_any_call(
        expected,
        info=getattr(processors, info_name),
        dummy_inputs=getattr(processors, dummy_name),
    )
    register.return_value.assert_any_call(getattr(processors, model_name))
    if model_type == "gemma4":
        assert register.call_count == 2
        register.return_value.assert_any_call(
            processors.TransformersMultiModalForCausalLM
        )
    else:
        register.assert_called_once()
        register.return_value.assert_called_once()


@pytest.mark.parametrize("model_type", ["whisper", "unregistered_model"])
def test_other_models_do_not_select_cohere_processor(monkeypatch, model_type):
    register = Mock()
    monkeypatch.setattr(processors.MULTIMODAL_REGISTRY, "register_processor", register)
    processors.register_qaic_custom_mm_processor(model_type)
    register.assert_not_called()
