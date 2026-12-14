# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Host regressions for decoder tokens and positions crossing QAIC prefill."""

from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest

from vllm.inputs import build_enc_dec_input
from vllm_qaic.model_loader.qaic import QaicCausalLM


class _Session:
    def __init__(self):
        self.input_names = []
        self.output_names = []
        self.prefill_available_exec_objs = Queue()
        self.prefill_available_exec_objs.put(0)
        self.submissions = []

    def np_run(self, inputs, is_prefill):
        self.submissions.append(
            (is_prefill, {name: value.copy() for name, value in inputs.items()})
        )
        return self.prefill_available_exec_objs.get_nowait() if is_prefill else 1

    def complete_inf(self, index, is_prefill):
        if is_prefill:
            self.prefill_available_exec_objs.put(index)


@pytest.fixture
def model():
    return SimpleNamespace(
        config=SimpleNamespace(
            model_type="cohere_asr", bos_token_id=4, decoder_start_token_id=13764
        ),
        session=_Session(),
        prefill_seq_len=1,
        uses_mrope=False,
        pad=np.full(4, -1, dtype=np.int64),
        ignore_batch_index=False,
        include_sampler=False,
        comp_ctx_lengths_prefill=None,
        comp_ctx_lengths_decode=None,
        _dflash_prefill_hidden_scratch=None,
        use_async_scheduling=False,
        default_mm_kwargs={"input_features": np.zeros((1, 8, 1), np.float16)},
        decode_batch_inputs_by_k={
            0: {
                "input_ids": np.zeros((2, 1), np.int64),
                "position_ids": np.full((2, 1), -1, np.int64),
                "batch_index": np.arange(2, dtype=np.int64).reshape(2, 1),
                "input_features": np.zeros((2, 8, 1), np.float16),
                "feature_lengths": np.ones(2, np.int64),
            }
        },
        active_k=0,
        decode_bsz=2,
        is_spec_decode_target_model=False,
    )


def _cohere_prefix(language_id=62, punctuation_id=5):
    # Native checkpoint control IDs: initial whitespace, context, transcript,
    # emotion, language twice, punctuation, inverse text normalization and tags.
    return [13764, 7, 4, 16, language_id, language_id, punctuation_id, 9, 11, 13]


def _render_decoder_tokens(prefix):
    # This is the upstream input-builder boundary, not a running renderer.
    # Cohere's processor supplies a complete prefix and skips start insertion.
    rendered = build_enc_dec_input(
        encoder_input={
            "type": "multimodal",
            "encoder_prompt_token_ids": [0],
            "prompt_token_ids": list(prefix),
            "mm_kwargs": {},
            "mm_hashes": {},
            "mm_placeholders": {},
        },
        decoder_input=None,
        decoder_start_token_id=4,
        skip_decoder_start_token=True,
    )
    return np.asarray(rendered["decoder_prompt"]["prompt_token_ids"], np.int64)


def _run_prefill(
    model, tokens, positions, batch_indices=None, lengths=None, *, mm_kwargs_list=None
):
    if mm_kwargs_list is None:
        mm_kwargs_list = [
            {
                "input_features": np.ones((1, 8, 32), np.float16),
                "feature_lengths": np.array([31 - index], np.int64),
            }
            for index in range(1 if lengths is None else len(lengths))
        ]
    QaicCausalLM._run_prefill(
        model,
        input_ids=tokens,
        positions=positions,
        batch_indices=np.array([0], np.int64)
        if batch_indices is None
        else np.asarray(batch_indices, np.int64),
        prefill_cum_sum=np.array([tokens.size], np.int64)
        if lengths is None
        else np.cumsum(lengths),
        pending_exec_queue=Queue(),
        logits=None,
        mm_kwargs_list=mm_kwargs_list,
    )
    return [inputs for is_prefill, inputs in model.session.submissions if is_prefill]


def _prefill_and_decode(model, prefix, offset):
    tokens = _render_decoder_tokens(prefix)
    np.testing.assert_array_equal(tokens, prefix)
    positions = np.arange(offset, offset + len(prefix), dtype=np.int64)
    prefills = _run_prefill(model, tokens, positions)
    QaicCausalLM._run_decode(
        model,
        input_ids=np.array([42], np.int64),
        positions=np.array([offset + len(prefix)], np.int64),
        batch_indices=np.array([0], np.int64),
        logits=None,
    )
    return prefills, model.session.submissions[-1][1]


@pytest.mark.parametrize("language_id", [62, 28], ids=["en", "ar"])
@pytest.mark.parametrize("punctuation_id", [5, 6])
@pytest.mark.parametrize("offset", [0, 17])
@pytest.mark.parametrize("model_type", ["cohere_asr", "other_audio"])
def test_complete_prefix_preserves_tokens_positions_and_retained_audio(
    model, language_id, punctuation_id, offset, model_type
):
    # The synthetic name verifies serving depends on audio inputs, not the name.
    model.config.model_type = model_type
    prefix = _cohere_prefix(language_id, punctuation_id)
    prefills, decode = _prefill_and_decode(model, prefix, offset)
    np.testing.assert_array_equal(
        np.concatenate([inputs["input_ids"].ravel() for inputs in prefills]), prefix
    )
    np.testing.assert_array_equal(
        np.concatenate([inputs["position_ids"].ravel() for inputs in prefills]),
        np.arange(offset, offset + len(prefix)),
    )
    np.testing.assert_array_equal(prefills[0]["input_features"], 1)
    for inputs in prefills[1:]:
        assert inputs["input_features"].shape == (1, 8, 1)
        np.testing.assert_array_equal(inputs["input_features"], 0)
    for inputs in prefills:
        np.testing.assert_array_equal(inputs["feature_lengths"], [31])
    np.testing.assert_array_equal(decode["feature_lengths"][0], 31)
    assert decode["position_ids"][0, 0] == offset + len(prefix)


def test_audio_prefix_uses_decode_default_without_optional_length_binding(model):
    model.config.model_type = "other_audio"
    model.decode_batch_inputs_by_k[0].pop("feature_lengths")
    prefills = _run_prefill(
        model,
        np.array([4, 16, 62], np.int64),
        np.arange(3, dtype=np.int64),
        mm_kwargs_list=[{"input_features": np.ones((1, 8, 32), np.float16)}],
    )
    np.testing.assert_array_equal(prefills[0]["input_features"], 1)
    for inputs in prefills[1:]:
        np.testing.assert_array_equal(
            inputs["input_features"], model.default_mm_kwargs["input_features"]
        )
    assert all("feature_lengths" not in inputs for inputs in prefills)


def test_retained_encoder_mask_does_not_copy_lengths_into_decode(model):
    model.session.output_names = ["encoder_attention_mask_RetainedState"]
    original = model.decode_batch_inputs_by_k[0]["feature_lengths"].copy()
    prefills, decode = _prefill_and_decode(model, _cohere_prefix(), 0)
    np.testing.assert_array_equal(prefills[0]["feature_lengths"], [31])
    np.testing.assert_array_equal(decode["feature_lengths"], original)
    assert "encoder_attention_mask" not in decode


@pytest.mark.parametrize(
    "prefix", [[4, 16, 62, 62, 6, 9, 11, 13], [4, *_cohere_prefix()]]
)
@pytest.mark.parametrize("offset", [0, 17])
def test_explicit_decoder_prefix_is_not_rewritten_from_its_first_token(
    model, prefix, offset
):
    # Token value alone cannot distinguish caller-supplied BOS from an
    # accidentally prepended token. The upstream builder preserves both.
    prefills, _ = _prefill_and_decode(model, prefix, offset)
    np.testing.assert_array_equal(
        np.concatenate([inputs["input_ids"].ravel() for inputs in prefills]), prefix
    )
    np.testing.assert_array_equal(
        np.concatenate([inputs["position_ids"].ravel() for inputs in prefills]),
        np.arange(offset, offset + len(prefix)),
    )


@pytest.mark.parametrize("offset", [0, 17])
def test_prefill_and_scheduler_decode_positions_are_contiguous(model, offset):
    prefills, decode = _prefill_and_decode(model, [4, 16, 62], offset)
    assert prefills[-1]["position_ids"][0, -1] + 1 == decode["position_ids"][0, 0]


def test_single_supplied_bos_is_preserved(model):
    prefills, decode = _prefill_and_decode(model, [4], 0)
    np.testing.assert_array_equal(prefills[0]["input_ids"], [[4]])
    assert decode["position_ids"][0, 0] == 1


@pytest.mark.parametrize("missing", [False, True])
def test_prefix_does_not_require_a_configured_bos(model, missing):
    if missing:
        del model.config.bos_token_id
    else:
        model.config.bos_token_id = None
    prefills, _ = _prefill_and_decode(model, [4, 16, 62], 0)
    np.testing.assert_array_equal(
        np.concatenate([inputs["input_ids"].ravel() for inputs in prefills]),
        [4, 16, 62],
    )


def test_whisper_existing_single_start_token_behavior_is_unchanged(model):
    model.config.model_type = "whisper"
    model.config.decoder_start_token_id = 7
    prefills = _run_prefill(
        model, np.array([4, 16, 62], np.int64), np.arange(3, dtype=np.int64)
    )
    assert len(prefills) == 1
    np.testing.assert_array_equal(prefills[0]["input_ids"], [[7]])
    np.testing.assert_array_equal(prefills[0]["position_ids"], [[0]])


def test_generic_text_prefill_padding_is_unchanged(model):
    model.config.model_type = "generic_text"
    model.prefill_seq_len = 4
    model.default_mm_kwargs = None
    tokens = np.array([4, 16, 62, 9, 11, 13], np.int64)
    prefills = _run_prefill(
        model, tokens, np.arange(6, dtype=np.int64), mm_kwargs_list=[{}]
    )
    assert all("input_features" not in inputs for inputs in prefills)
    np.testing.assert_array_equal(
        np.concatenate([inputs["input_ids"].ravel() for inputs in prefills]),
        [4, 16, 62, 9, 11, 13, -1, -1],
    )
    np.testing.assert_array_equal(
        np.concatenate([inputs["position_ids"].ravel() for inputs in prefills]),
        [0, 1, 2, 3, 4, 5, -1, -1],
    )


def test_request_prefixes_and_retained_lengths_do_not_leak_between_slots(model):
    first = _cohere_prefix()
    second = [4, 16, 28]
    tokens = np.concatenate(
        [_render_decoder_tokens(first), _render_decoder_tokens(second)]
    )
    prefills = _run_prefill(
        model,
        tokens,
        np.concatenate([np.arange(len(first)), np.arange(len(second))]),
        batch_indices=[0, 1],
        lengths=[len(first), len(second)],
    )
    for index, prefix in enumerate([first, second]):
        inputs = [item for item in prefills if item["batch_index"][0, 0] == index]
        np.testing.assert_array_equal(
            np.concatenate([item["input_ids"].ravel() for item in inputs]), prefix
        )
        np.testing.assert_array_equal(
            np.concatenate([item["position_ids"].ravel() for item in inputs]),
            np.arange(len(prefix)),
        )
    np.testing.assert_array_equal(
        model.decode_batch_inputs_by_k[0]["feature_lengths"], [31, 30]
    )


@pytest.mark.parametrize("model_type", ["cohere_asr", "other_audio"])
@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("valid_frames", [7, 31])
def test_prefill_copies_original_length_by_input_capability(
    model, model_type, slot, valid_frames
):
    # Synthetic slots exercise host buffer indexing, not BS2 model support.
    model.config.model_type = model_type
    processor_length = np.array([valid_frames], np.int64)
    prefills = _run_prefill(
        model,
        np.array([4, 16, 62], np.int64),
        np.arange(3, dtype=np.int64),
        batch_indices=[slot],
        mm_kwargs_list=[
            {
                "input_features": np.ones((1, 8, 32), np.float16),
                "feature_lengths": processor_length,
            }
        ],
    )
    expected = np.ones(2, np.int64)
    expected[slot] = valid_frames
    np.testing.assert_array_equal(
        model.decode_batch_inputs_by_k[0]["feature_lengths"], expected
    )
    np.testing.assert_array_equal(processor_length, [valid_frames])
    for inputs in prefills:
        np.testing.assert_array_equal(inputs["feature_lengths"], [valid_frames])


@pytest.mark.parametrize("slot", [0, 1])
def test_slot_reuse_replaces_length_without_aliasing_processor_metadata(model, slot):
    decode_inputs = model.decode_batch_inputs_by_k[0]
    length_buffer = decode_inputs["feature_lengths"]
    length_buffer[1 - slot] = 19
    for valid_frames in (31, 7):
        processor_length = np.array([valid_frames], np.int64)
        _run_prefill(
            model,
            np.array([4, 16, 62], np.int64),
            np.arange(3, dtype=np.int64),
            batch_indices=[slot],
            mm_kwargs_list=[
                {
                    "input_features": np.ones((1, 8, 32), np.float16),
                    "feature_lengths": processor_length,
                }
            ],
        )
        assert decode_inputs["feature_lengths"] is length_buffer
        assert length_buffer[slot] == valid_frames
        assert length_buffer[1 - slot] == 19
        processor_length[0] = 0
        assert length_buffer[slot] == valid_frames


@pytest.mark.parametrize("valid_frames", [7, 31])
def test_decode_uses_original_length_not_dummy_feature_width(model, valid_frames):
    _run_prefill(
        model,
        np.array([4, 16, 62], np.int64),
        np.arange(3, dtype=np.int64),
        mm_kwargs_list=[
            {
                "input_features": np.ones((1, 8, 32), np.float16),
                "feature_lengths": np.array([valid_frames], np.int64),
            }
        ],
    )
    QaicCausalLM._run_decode(
        model,
        input_ids=np.array([42], np.int64),
        positions=np.array([3], np.int64),
        batch_indices=np.array([0], np.int64),
        logits=None,
    )
    is_prefill, inputs = model.session.submissions[-1]
    assert not is_prefill
    assert inputs["input_features"].shape[-1] == 1
    np.testing.assert_array_equal(inputs["input_features"], 0)
    assert inputs["feature_lengths"][0] == valid_frames


@pytest.mark.parametrize("model_type", ["whisper", "generic_text"])
def test_prefill_without_length_input_does_not_add_decode_length_state(
    model, model_type
):
    model.config.model_type = model_type
    del model.decode_batch_inputs_by_k[0]["feature_lengths"]
    kwargs = {"input_features": np.ones((1, 8, 32), np.float16)}
    _run_prefill(
        model,
        np.array([4, 16, 62], np.int64),
        np.arange(3, dtype=np.int64),
        mm_kwargs_list=[kwargs] if model_type == "whisper" else [],
    )
    assert "feature_lengths" not in model.decode_batch_inputs_by_k[0]
    assert all(
        "feature_lengths" not in inputs for _, inputs in model.session.submissions
    )
