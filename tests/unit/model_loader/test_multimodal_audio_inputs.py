# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Host regressions for binding-driven speech input preparation."""

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from transformers.models.cohere_asr import CohereAsrFeatureExtractor
from transformers.models.whisper import WhisperFeatureExtractor

from vllm_qaic.model_loader.qaic_multimodal import QaicMultiModal


def make_audio_model(
    model_type, with_lengths, dtype=np.float32, bf16=False, *, feature_shape=(1, 8, 32)
):
    bindings = {"input_features": (list(feature_shape), np.dtype(dtype))}
    if with_lengths:
        bindings["feature_lengths"] = ([1], np.dtype(np.int64))
    model = SimpleNamespace(
        config=SimpleNamespace(model_type=model_type),
        session=SimpleNamespace(
            input_names=list(bindings),
            binding_index_map={name: index for index, name in enumerate(bindings)},
            is_bfloat16_binding=lambda name: bf16 and name == "input_features",
        ),
        mm_input_info={},
        mm_output_info={},
        default_mm_kwargs=None,
        decode_batch_inputs={},
        get_io_shape_and_dtype=lambda name, is_input=True: (
            bindings.get(name) if is_input else None
        ),
    )
    model._to_np = MethodType(QaicMultiModal._to_np, model)
    model._pad_or_crop = MethodType(QaicMultiModal._pad_or_crop, model)
    QaicMultiModal._load_multimodal(model)
    return model


@pytest.mark.parametrize("model_type", ["whisper", "cohere_asr", "other_audio"])
@pytest.mark.parametrize("with_lengths", [False, True])
def test_audio_bindings_select_decode_defaults(model_type, with_lengths):
    model = make_audio_model(model_type, with_lengths, dtype=np.float16)
    assert ("feature_lengths" in model.mm_input_info) == with_lengths
    features = model.decode_batch_inputs["input_features"]
    assert features.shape == (1, 8, 1)
    assert features.dtype == np.float16
    np.testing.assert_array_equal(features, np.zeros((1, 8, 1)))
    assert ("feature_lengths" in model.decode_batch_inputs) == with_lengths
    if with_lengths:
        lengths = model.decode_batch_inputs["feature_lengths"]
        assert lengths.dtype == np.int64
        np.testing.assert_array_equal(lengths, [1])


@pytest.mark.parametrize("model_type", ["whisper", "cohere_asr", "other_audio"])
@pytest.mark.parametrize("with_lengths", [False, True])
def test_audio_input_handling_depends_on_binding_not_model_name(
    model_type, with_lengths
):
    model = make_audio_model(model_type, with_lengths, dtype=np.float16)
    physical_width = 8 if with_lengths else 32
    features = torch.arange(8 * physical_width, dtype=torch.float32).reshape(
        1, 8, physical_width
    )
    kwargs = {"length": torch.tensor([7], dtype=torch.int32)} if with_lengths else {}

    inputs, count = QaicMultiModal.parse_and_validate_multimodal_raw_input(
        model, input_features=features, **kwargs
    )

    assert count == 1
    assert set(inputs) == (
        {"input_features", "feature_lengths"} if with_lengths else {"input_features"}
    )
    assert inputs["input_features"].shape == (1, 8, 32)
    assert inputs["input_features"].dtype == np.float16
    np.testing.assert_array_equal(
        inputs["input_features"][..., :physical_width],
        features.numpy().astype(np.float16),
    )
    np.testing.assert_array_equal(inputs["input_features"][..., physical_width:], 0)
    if with_lengths:
        assert inputs["feature_lengths"].dtype == np.int64
        np.testing.assert_array_equal(inputs["feature_lengths"], [7])


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_audio_padding_preserves_processor_valid_length(batched, dtype):
    # Use a non-Cohere name to ensure optional length handling is binding-based.
    model = make_audio_model("other_audio", with_lengths=True, dtype=dtype)
    features = torch.arange(64, dtype=torch.float32).reshape(8, 8) / 7
    if batched:
        features = features.unsqueeze(0)
    inputs, count = QaicMultiModal.parse_and_validate_multimodal_raw_input(
        model, input_features=features, length=torch.tensor([7], dtype=torch.int32)
    )
    assert count == 1
    assert set(inputs) == {"input_features", "feature_lengths"}
    assert inputs["input_features"].shape == (1, 8, 32)
    assert inputs["input_features"].dtype == dtype
    np.testing.assert_array_equal(
        inputs["input_features"][..., :8],
        features.numpy().reshape(1, 8, 8).astype(dtype),
    )
    np.testing.assert_array_equal(inputs["input_features"][..., 8:], 0)
    assert inputs["feature_lengths"].dtype == np.int64
    np.testing.assert_array_equal(inputs["feature_lengths"], [7])


@pytest.mark.parametrize("batched", [False, True])
def test_whisper_fixed_features_are_unchanged_without_length_binding(batched):
    model = make_audio_model("whisper", with_lengths=False)
    features = torch.arange(256, dtype=torch.float32).reshape(8, 32)
    if batched:
        features = features.unsqueeze(0)
    inputs, count = QaicMultiModal.parse_and_validate_multimodal_raw_input(
        model, input_features=features
    )
    assert count == 1
    assert set(inputs) == {"input_features"}
    np.testing.assert_array_equal(
        inputs["input_features"], features.numpy().reshape(1, 8, 32)
    )


@pytest.mark.parametrize("model_type", ["whisper", "cohere_asr", "other_audio"])
@pytest.mark.parametrize("batched", [False, True])
def test_audio_without_length_binding_rejects_short_features(model_type, batched):
    model = make_audio_model(model_type, with_lengths=False)
    features = torch.ones(8, 8)
    if batched:
        features = features.unsqueeze(0)
    # Extra processor metadata cannot authorize padding absent a QPC binding.
    with pytest.raises(ValueError, match="without a feature_lengths binding"):
        QaicMultiModal.parse_and_validate_multimodal_raw_input(
            model, input_features=features, length=torch.tensor([7])
        )


@pytest.mark.parametrize("target_frames", [2048, 3504, 4096])
@pytest.mark.parametrize("with_lengths", [False, True])
@pytest.mark.parametrize("width_case", ["short", "exact", "overflow"])
def test_audio_feature_capacity_follows_qpc_binding(
    target_frames, with_lengths, width_case
):
    model = make_audio_model(
        "other_audio",
        with_lengths,
        dtype=np.float16,
        feature_shape=(1, 128, target_frames),
    )
    physical_width = {
        "short": 101,
        "exact": target_frames,
        "overflow": target_frames + 1,
    }[width_case]
    features = (
        torch.arange(128 * physical_width, dtype=torch.float32).reshape(
            1, 128, physical_width
        )
        / 4096
    )
    kwargs = {"length": torch.tensor([100])} if with_lengths else {}
    if width_case == "overflow":
        with pytest.raises(ValueError, match="exceeds the QPC encoder binding"):
            QaicMultiModal.parse_and_validate_multimodal_raw_input(
                model, input_features=features, **kwargs
            )
        return
    if width_case == "short" and not with_lengths:
        with pytest.raises(ValueError, match="without a feature_lengths binding"):
            QaicMultiModal.parse_and_validate_multimodal_raw_input(
                model, input_features=features, **kwargs
            )
        return
    inputs, count = QaicMultiModal.parse_and_validate_multimodal_raw_input(
        model, input_features=features, **kwargs
    )
    assert count == 1
    assert inputs["input_features"].shape == (1, 128, target_frames)
    assert inputs["input_features"].dtype == np.float16
    np.testing.assert_array_equal(
        inputs["input_features"][..., :physical_width],
        features.numpy().astype(np.float16),
    )
    np.testing.assert_array_equal(inputs["input_features"][..., physical_width:], 0)
    if with_lengths:
        np.testing.assert_array_equal(inputs["feature_lengths"], [100])
    else:
        assert set(inputs) == {"input_features"}


def test_native_whisper_waveform_padding_is_preserved():
    extractor = WhisperFeatureExtractor()
    processed = extractor(
        np.zeros(extractor.sampling_rate, dtype=np.float32),
        sampling_rate=extractor.sampling_rate,
        return_tensors="pt",
    )
    features = processed.input_features
    assert features.shape == (1, 80, 3000)
    # Native silence features are not equivalent to appended zero mel frames.
    assert features[0, 0, -1].item() == -1.5
    model = make_audio_model(
        "whisper",
        with_lengths=False,
        dtype=np.float16,
        feature_shape=tuple(features.shape),
    )
    inputs, count = QaicMultiModal.parse_and_validate_multimodal_raw_input(
        model, input_features=features
    )
    assert count == 1
    assert set(inputs) == {"input_features"}
    np.testing.assert_array_equal(
        inputs["input_features"], features.numpy().astype(np.float16)
    )


@pytest.mark.parametrize("with_lengths", [False, True])
def test_audio_overflow_is_rejected_without_truncation(with_lengths):
    model = make_audio_model("other_audio", with_lengths)
    kwargs = {"length": torch.tensor([33])} if with_lengths else {}
    with pytest.raises(
        ValueError, match="Input feature length exceeds the QPC encoder binding"
    ):
        QaicMultiModal.parse_and_validate_multimodal_raw_input(
            model, input_features=torch.zeros(8, 33), **kwargs
        )


def test_audio_padding_preserves_bf16_numerical_values_before_session_packing():
    model = make_audio_model(
        "other_audio", with_lengths=True, dtype=np.float16, bf16=True
    )
    features = (torch.arange(64).reshape(8, 8) / 7).to(torch.bfloat16)
    inputs, _ = QaicMultiModal.parse_and_validate_multimodal_raw_input(
        model, input_features=features, length=torch.tensor([7])
    )
    assert inputs["input_features"].dtype == np.float32
    np.testing.assert_array_equal(
        inputs["input_features"][..., :8], features.float().numpy().reshape(1, 8, 8)
    )
    np.testing.assert_array_equal(inputs["input_features"][..., 8:], 0)


@pytest.mark.parametrize("with_lengths", [False, True])
@pytest.mark.parametrize(
    "shape",
    [(64,), (1, 1, 8, 8), (4, 16), (1, 4, 16), (2, 8, 4)],
    ids=["flat", "extra-axis", "wrong-mel", "batched-wrong-mel", "two-audios"],
)
def test_audio_shape_is_not_reinterpreted_to_match_binding(shape, with_lengths):
    model = make_audio_model("other_audio", with_lengths)
    kwargs = {"length": torch.tensor([7])} if with_lengths else {}
    with pytest.raises(ValueError, match="Input feature batch/mel dimensions"):
        QaicMultiModal.parse_and_validate_multimodal_raw_input(
            model, input_features=torch.zeros(shape), **kwargs
        )


@pytest.mark.parametrize("with_lengths", [False, True])
def test_audio_requires_a_nonempty_physical_time_axis(with_lengths):
    model = make_audio_model("other_audio", with_lengths)
    kwargs = {"length": torch.tensor([0])} if with_lengths else {}
    with pytest.raises(ValueError, match="at least one frame"):
        QaicMultiModal.parse_and_validate_multimodal_raw_input(
            model, input_features=torch.zeros(8, 0), **kwargs
        )


@pytest.mark.parametrize("length", [-1, 9, 33])
def test_audio_valid_length_is_bounded_by_original_physical_width(length):
    model = make_audio_model("other_audio", with_lengths=True)
    with pytest.raises(ValueError, match="original physical feature width"):
        QaicMultiModal.parse_and_validate_multimodal_raw_input(
            model, input_features=torch.zeros(8, 8), length=torch.tensor([length])
        )


@pytest.mark.parametrize("length", [7.0, 7.5, float("nan"), float("inf"), True])
def test_audio_valid_length_is_not_silently_cast_to_integer(length):
    model = make_audio_model("other_audio", with_lengths=True)
    with pytest.raises(ValueError, match="integer dtype"):
        QaicMultiModal.parse_and_validate_multimodal_raw_input(
            model, input_features=torch.zeros(8, 8), length=torch.tensor([length])
        )


@pytest.mark.parametrize("length", [torch.tensor([7, 7]), torch.tensor([[7]])])
def test_audio_length_shape_is_not_flattened_or_broadcast(length):
    model = make_audio_model("other_audio", with_lengths=True)
    with pytest.raises(ValueError, match="Feature length shape"):
        QaicMultiModal.parse_and_validate_multimodal_raw_input(
            model, input_features=torch.zeros(8, 8), length=length
        )


def test_audio_requires_processor_length_when_qpc_has_length_binding():
    model = make_audio_model("other_audio", with_lengths=True)
    with pytest.raises(ValueError, match="requires processor-provided lengths"):
        QaicMultiModal.parse_and_validate_multimodal_raw_input(
            model, input_features=torch.zeros(8, 8)
        )


@pytest.mark.parametrize("length", [0, 7, 8])
@pytest.mark.parametrize("batched_length", [False, True])
def test_audio_scalar_or_vector_validity_survives_time_padding(length, batched_length):
    model = make_audio_model("other_audio", with_lengths=True)
    validity = torch.tensor([length] if batched_length else length, dtype=torch.int32)
    inputs, _ = QaicMultiModal.parse_and_validate_multimodal_raw_input(
        model, input_features=torch.ones(8, 8), length=validity
    )
    np.testing.assert_array_equal(inputs["feature_lengths"], [length])
    assert inputs["feature_lengths"].dtype == np.int64
    np.testing.assert_array_equal(inputs["input_features"][..., :8], 1)
    np.testing.assert_array_equal(inputs["input_features"][..., 8:], 0)


@pytest.mark.parametrize("valid_frames", [6, 7, 8, 12])
def test_audio_padding_preserves_native_extractor_values_and_validity(valid_frames):
    extractor = CohereAsrFeatureExtractor(feature_size=8, dither=0)
    time = np.arange(valid_frames * extractor.hop_length) / extractor.sampling_rate
    audio = (0.2 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    processed = extractor(
        audio, sampling_rate=extractor.sampling_rate, return_tensors="pt"
    )
    # The QAIC processor converts native time-major features to mel-major.
    features = processed.input_features.transpose(1, 2).contiguous()
    lengths = processed.attention_mask.sum(-1)
    assert features.shape == (1, 8, valid_frames + 1)
    np.testing.assert_array_equal(lengths.numpy(), [valid_frames])
    model = make_audio_model("other_audio", with_lengths=True, dtype=np.float16)
    inputs, _ = QaicMultiModal.parse_and_validate_multimodal_raw_input(
        model, input_features=features, length=lengths
    )
    np.testing.assert_array_equal(
        inputs["input_features"][..., : features.shape[-1]],
        features.numpy().astype(np.float16),
    )
    np.testing.assert_array_equal(
        inputs["input_features"][..., features.shape[-1] :], 0
    )
    np.testing.assert_array_equal(inputs["feature_lengths"], lengths.numpy())


def test_audio_invalid_validity_is_rejected_before_shared_padding(monkeypatch):
    model = make_audio_model("other_audio", with_lengths=True)

    def unexpected_padding(*args, **kwargs):
        pytest.fail("Invalid lengths must be rejected before padding.")

    monkeypatch.setattr(model, "_pad_or_crop", unexpected_padding)
    with pytest.raises(ValueError, match="original physical feature width"):
        QaicMultiModal.parse_and_validate_multimodal_raw_input(
            model, input_features=torch.zeros(8, 8), length=torch.tensor([9])
        )


def test_audio_padding_preserves_raw_bf16_storage_bits():
    model = make_audio_model(
        "other_audio", with_lengths=True, dtype=np.float16, bf16=True
    )
    features = (torch.arange(64).reshape(8, 8) / 7).to(torch.bfloat16)
    storage = features.view(torch.float16)
    inputs, _ = QaicMultiModal.parse_and_validate_multimodal_raw_input(
        model, input_features=storage, length=torch.tensor([7])
    )
    assert inputs["input_features"].dtype == np.float16
    np.testing.assert_array_equal(
        inputs["input_features"][..., :8].view(np.uint16),
        storage.numpy().reshape(1, 8, 8).view(np.uint16),
    )
    np.testing.assert_array_equal(inputs["input_features"][..., 8:], 0)
