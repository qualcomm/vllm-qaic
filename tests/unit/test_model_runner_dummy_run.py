# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Host regressions for the shared AOT prefill/decode warmup path."""

import ast
import inspect
import textwrap
from contextlib import nullcontext
from queue import Queue
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

import vllm_qaic.model_loader.qaic_custom_mm_processor as processors
import vllm_qaic.worker.model_runner as model_runner
from vllm_qaic.worker.model_runner import QaicModelRunnerAoT


class WarmupModel:
    def __init__(
        self,
        model_type,
        is_encoder_decoder,
        with_lengths=False,
        dtype=np.float32,
        audio=True,
        paged=True,
    ):
        self.config = SimpleNamespace(
            model_type=model_type, decoder_start_token_id=7, bos_token_id=3
        )
        self.disagg_serving_en = False
        self.is_vision_encoder = False
        self.is_multimodal_model = audio or model_type == "vlm"
        self.decode_bsz = 2
        self.prefill_bsz = 1
        self.prefill_seq_len = 1 if is_encoder_decoder else 4
        self.vocab_size = 11
        self.num_gpu_blocks_per_batch = 3
        self.session = SimpleNamespace(input_names=["block_table"] if paged else [])
        self.mm_input_info = {}
        self.default_mm_kwargs = None
        if audio:
            self.mm_input_info["input_features"] = ([1, 8, 32], np.dtype(dtype))
            self.default_mm_kwargs = {
                "input_features": np.zeros((1, 8, 1), dtype=dtype)
            }
            if with_lengths:
                self.mm_input_info["feature_lengths"] = ([1], np.dtype(np.int64))
                self.default_mm_kwargs["feature_lengths"] = np.array(
                    [7], dtype=np.int64
                )
        elif model_type == "vlm":
            self.default_mm_kwargs = {"image_idx": np.array([[0]], dtype=np.int64)}
        self.calls = []
        self.pending_prefill = Queue()
        self.async_scheduling_exec_timeout = 0.1
        self.decode_execObj_idx = 42
        self.decode_submitted = False

    def __call__(self, **kwargs):
        self.calls.append(("prefill" if kwargs["is_prompt"] else "decode", kwargs))
        if kwargs["is_prompt"]:
            for index in range(self.prefill_bsz):
                self.pending_prefill.put(f"prefill-{index}")
            return self.pending_prefill
        self.decode_submitted = True
        return None

    def complete_inf(self, exec_obj_idx, is_prefill):
        if is_prefill:
            self.calls.append(("complete_prefill", exec_obj_idx))
        else:
            assert self.decode_submitted, "Completing decode before submission"
            assert exec_obj_idx == self.decode_execObj_idx
            self.calls.append(("complete_decode", exec_obj_idx))

    def disagg_dummy_run(self):
        self.calls.append(("disagg", None))


def make_runner(
    model_type="cohere_asr",
    is_encoder_decoder=True,
    with_lengths=True,
    dtype=np.float32,
    async_scheduling=False,
    audio=True,
    uses_mrope=False,
    include_sampler=False,
    lora=False,
    paged=True,
):
    model = WarmupModel(
        model_type, is_encoder_decoder, with_lengths, dtype, audio, paged
    )
    model.include_sampler = include_sampler

    runner = SimpleNamespace(
        model=model,
        model_config=SimpleNamespace(is_encoder_decoder=is_encoder_decoder),
        is_pooling_model=False,
        max_decode_tokens=2,
        uses_mrope=uses_mrope,
        lora_config=object() if lora else None,
        input_batch=SimpleNamespace(
            token_ids_cpu=np.array([[20, 21, 22, 23]], dtype=np.int64)
        ),
        arange_np=np.arange(32, dtype=np.int64),
        use_async_scheduling=async_scheduling,
        is_kv_consumer=False,
        create_logits_np=lambda batch, vocab, tokens=1: np.zeros(
            (batch, tokens, vocab), dtype=np.float32
        ),
        _dummy_ods_sampling_params=lambda batch: {"batch_size": batch},
        _tlm_hidden_buf=np.zeros((2, 1, 4), dtype=np.float32),
    )
    runner.complete_all_inf = MethodType(QaicModelRunnerAoT.complete_all_inf, runner)
    return runner


def test_cohere_warmup_stays_in_shared_dummy_run():
    assert not hasattr(QaicModelRunnerAoT, "_qaic_dummy_run_cohere_asr")
    tree = ast.parse(
        textwrap.dedent(inspect.getsource(QaicModelRunnerAoT._qaic_dummy_run))
    )
    assert not any(
        isinstance(node, ast.Attribute) and node.attr == "is_encoder_decoder"
        for node in ast.walk(tree)
    )
    assert any(
        isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Attribute)
        and node.left.attr == "model_type"
        and any(
            isinstance(value, ast.Constant) and value.value == "cohere_asr"
            for value in node.comparators
        )
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize("with_lengths", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_cohere_uses_full_prefill_then_cached_decode(
    with_lengths, dtype, async_scheduling
):
    runner = make_runner(
        with_lengths=with_lengths,
        dtype=dtype,
        async_scheduling=async_scheduling,
    )
    defaults = runner.model.default_mm_kwargs
    QaicModelRunnerAoT._qaic_dummy_run(runner)
    calls = runner.model.calls
    assert [phase for phase, _ in calls] == (
        ["prefill", "complete_prefill", "decode", "complete_decode"]
        if async_scheduling
        else ["prefill", "decode"]
    )
    if async_scheduling:
        assert runner.model.pending_prefill.empty()
        assert runner.model.prefill_bsz != runner.model.decode_bsz

    prefill = calls[0][1]
    decode = next(kwargs for phase, kwargs in calls if phase == "decode")
    features = prefill["mm_kwargs_list"][0]["input_features"]
    assert features.shape == (1, 8, 32)
    assert features.dtype == dtype
    np.testing.assert_array_equal(features, 0)
    np.testing.assert_array_equal(prefill["input_ids"], [7])
    np.testing.assert_array_equal(prefill["positions"], [0])
    np.testing.assert_array_equal(prefill["prefill_cum_sum"], [1])
    np.testing.assert_array_equal(decode["input_ids"], [7, 7, 7, 7])
    np.testing.assert_array_equal(decode["positions"], [1, 1, 1, 1])
    assert defaults["input_features"].shape == (1, 8, 1)
    assert prefill["mm_kwargs_list"][0] is not defaults
    assert decode["mm_kwargs_list"][0] is defaults
    assert ("feature_lengths" in prefill["mm_kwargs_list"][0]) == with_lengths
    if with_lengths:
        lengths = prefill["mm_kwargs_list"][0]["feature_lengths"]
        assert lengths.dtype == np.int64
        np.testing.assert_array_equal(lengths, [7])
        np.testing.assert_array_equal(defaults["feature_lengths"], [7])


def test_cohere_uses_bos_when_decoder_start_is_unspecified():
    runner = make_runner()
    runner.model.config.decoder_start_token_id = None
    QaicModelRunnerAoT._qaic_dummy_run(runner)
    prefill, decode = runner.model.calls
    np.testing.assert_array_equal(prefill[1]["input_ids"], [3])
    np.testing.assert_array_equal(decode[1]["input_ids"], [3, 3, 3, 3])


@pytest.mark.parametrize("model_type", ["whisper", "other_audio"])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_non_cohere_audio_keeps_main_dummy_run_path(model_type, async_scheduling):
    runner = make_runner(
        model_type=model_type,
        async_scheduling=async_scheduling,
    )
    # Non-Cohere models must not need Cohere's decoder-start/config/bindings.
    del runner.model.config.decoder_start_token_id
    del runner.model.config.bos_token_id
    del runner.model.mm_input_info
    QaicModelRunnerAoT._qaic_dummy_run(runner)
    assert [phase for phase, _ in runner.model.calls] == (
        ["decode", "prefill", "complete_prefill", "complete_decode"]
        if async_scheduling
        else ["decode", "prefill"]
    )
    calls = {
        phase: kwargs
        for phase, kwargs in runner.model.calls
        if phase in ("prefill", "decode")
    }
    np.testing.assert_array_equal(calls["decode"]["input_ids"], 0)
    np.testing.assert_array_equal(calls["decode"]["positions"], 0)
    np.testing.assert_array_equal(calls["prefill"]["input_ids"], [20])
    for kwargs in calls.values():
        assert kwargs["mm_kwargs_list"][0] is runner.model.default_mm_kwargs


@pytest.mark.parametrize("is_encoder_decoder", [False, True])
@pytest.mark.parametrize("uses_mrope", [False, True])
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize(
    "include_sampler,lora,paged", [(False, False, False), (True, True, True)]
)
def test_shared_dummy_run_preserves_sampling_and_non_audio_inputs(
    is_encoder_decoder, uses_mrope, async_scheduling, include_sampler, lora, paged
):
    runner = make_runner(
        model_type="vlm",
        is_encoder_decoder=is_encoder_decoder,
        audio=False,
        uses_mrope=uses_mrope,
        async_scheduling=async_scheduling,
        include_sampler=include_sampler,
        lora=lora,
        paged=paged,
    )
    QaicModelRunnerAoT._qaic_dummy_run(runner)
    expected_phases = ["decode", "prefill"]
    if async_scheduling:
        expected_phases = ["decode", "prefill", "complete_prefill", "complete_decode"]
        assert runner.model.pending_prefill.empty()
    assert [phase for phase, _ in runner.model.calls] == expected_phases
    calls = {
        phase: kwargs
        for phase, kwargs in runner.model.calls
        if phase in ("prefill", "decode")
    }
    decode, prefill = calls["decode"], calls["prefill"]
    np.testing.assert_array_equal(
        prefill["input_ids"],
        runner.input_batch.token_ids_cpu[:, : runner.model.prefill_seq_len].flatten(),
    )
    np.testing.assert_array_equal(decode["input_ids"], [0, 0, 0, 0])
    np.testing.assert_array_equal(decode["positions"], 0)
    expected_prefill_positions = np.arange(runner.model.prefill_seq_len)
    if uses_mrope:
        assert prefill["positions"].shape == (4, 1, runner.model.prefill_seq_len)
        assert decode["positions"].shape == (
            4,
            runner.model.decode_bsz * runner.max_decode_tokens,
        )
        expected_prefill_positions = np.tile(expected_prefill_positions, (4, 1, 1))
    np.testing.assert_array_equal(prefill["positions"], expected_prefill_positions)
    for phase, batch in (("decode", 2), ("prefill", 1)):
        kwargs = calls[phase]
        assert kwargs["sampling_params"] == (
            {"batch_size": batch} if include_sampler else None
        )
        if paged:
            assert kwargs["block_table"].shape == (batch, 3)
            np.testing.assert_array_equal(kwargs["block_table"], 0)
            np.testing.assert_array_equal(kwargs["slot_id"], np.zeros(batch))
        else:
            assert kwargs["block_table"] is None
            assert kwargs["slot_id"] is None
        if lora:
            np.testing.assert_array_equal(kwargs["lora_ids"], np.arange(batch))
        else:
            assert kwargs["lora_ids"] is None
        assert kwargs["mm_kwargs_list"][0] is runner.model.default_mm_kwargs
    assert decode["dflash_decode_hidden_buf"] is runner._tlm_hidden_buf


@pytest.mark.parametrize("skip", ["pooling", "vision", "disagg"])
def test_shared_dummy_run_preserves_skip_paths(skip):
    runner = make_runner()
    if skip == "pooling":
        runner.is_pooling_model = True
    elif skip == "vision":
        runner.model.is_vision_encoder = True
    else:
        runner.model.disagg_serving_en = True
    QaicModelRunnerAoT._qaic_dummy_run(runner)
    assert runner.model.calls == ([("disagg", None)] if skip == "disagg" else [])


@pytest.mark.parametrize(
    "model_type,is_multimodal",
    [
        ("cohere_asr", True),
        ("qwen2_5_vl", True),
        ("whisper", True),
        ("other_audio", True),
        ("causal", False),
    ],
)
def test_aot_runner_does_not_reregister_multimodal_processors(
    monkeypatch, model_type, is_multimodal
):
    events = []
    monkeypatch.setattr(
        processors,
        "register_qaic_custom_mm_processor",
        lambda name: events.append(("register", name)),
    )
    monkeypatch.setattr(model_runner, "_torch_cuda_wrapper", nullcontext)

    def stop_parent(self, config, device):
        events.append(("parent", model_type))
        raise RuntimeError("stop at parent multimodal budgeting")

    monkeypatch.setattr(model_runner.GPUModelRunner, "__init__", stop_parent)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            is_multimodal_model=is_multimodal,
            hf_config=SimpleNamespace(model_type=model_type),
        )
    )
    with pytest.raises(RuntimeError, match="stop at parent multimodal budgeting"):
        QaicModelRunnerAoT(config, torch.device("cpu"))
    # Registration belongs to the existing platform configuration path.
    assert events == [("parent", model_type)]
