# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""DFlash uses the completed-prefill handoff, without a streaming connector."""

from collections import deque
from contextlib import nullcontext
import json
from pathlib import Path
from queue import Queue
import re
import runpy
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from vllm.config import CompilationMode

from vllm_qaic.distributed.kv_transfer.kv_connector.v1 import qaic_connector
from vllm_qaic.model_loader.qaic import QaicCausalLM
from vllm_qaic.model_loader.qaic import QaicCompilationComplete
from vllm_qaic.model_loader.qaic_session_np import QAICInferenceSession, aicapi
from vllm_qaic.platform import QaicPlatform
from vllm_qaic.spec_decode.dflash_draft_model import QaicDFlashProposer
from vllm_qaic.utils.qaic_utils import KVCacheKind
from vllm_qaic.worker.model_runner import QaicModelRunnerAoT


@pytest.fixture
def connector_factory(monkeypatch):
    monkeypatch.setattr(
        qaic_connector.KVConnectorBase_V1, "__init__", lambda *a, **k: None
    )
    monkeypatch.setattr(qaic_connector.zmq, "Context", Mock())
    monkeypatch.setattr(qaic_connector, "make_zmq_socket", Mock())
    monkeypatch.setattr(qaic_connector.signal, "signal", Mock())
    monkeypatch.setattr(qaic_connector.atexit, "register", Mock())

    def make(method="dflash", hybrid=True, producer=True):
        config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_role="kv_producer" if producer else "kv_consumer",
                kv_rank=0,
                kv_port=12345,
                kv_ip="127.0.0.1",
            ),
            model_config=SimpleNamespace(is_hybrid=hybrid),
            speculative_config=(
                SimpleNamespace(use_dflash=lambda: method == "dflash")
                if method is not None
                else None
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=1, async_scheduling=False),
        )
        return qaic_connector.QaicConnector(
            config, qaic_connector.KVConnectorRole.SCHEDULER
        )

    return make


@pytest.mark.parametrize("method", [None, "ngram", "draft_model", "dflash"])
@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("producer", [False, True])
def test_connector_truncation_preserves_dflash_pipeline_contract(
    connector_factory, method, hybrid, producer
):
    connector = connector_factory(method, hybrid, producer)
    request = SimpleNamespace(
        prompt_token_ids=list(range(5)),
        _all_token_ids=list(range(5)),
        num_prompt_tokens=5,
        max_tokens=1,
        kv_transfer_params={},
    )
    assert connector.get_num_new_matched_tokens(request, 0) == (
        0 if producer else 4,
        False,
    )
    expected_length = 4 if producer and hybrid and method != "dflash" else 5
    assert request.num_prompt_tokens == expected_length
    assert request.prompt_token_ids == list(range(expected_length))
    assert request._all_token_ids == list(range(expected_length))
    assert connector._handoff_token_ids(request) == list(range(5))
    connector.get_num_new_matched_tokens(request, 0)
    assert request.num_prompt_tokens == expected_length


@pytest.fixture
def pipeline():
    available, pending = Queue(), {}
    for slot in range(2):
        available.put(slot)
    handoffs, output_ids = [], set()

    def submit(inputs, last_chunk, kv_cache_buffers):
        index = available.get_nowait()
        pending[index] = (inputs, inputs["position_ids"].copy())
        assert id(inputs["hidden_states"]) not in output_ids
        output_ids.add(id(inputs["hidden_states"]))
        if last_chunk:
            handoffs.append(kv_cache_buffers)
        else:
            assert kv_cache_buffers is None
        return index

    def complete(index, is_prefill):
        assert is_prefill
        inputs, saved_positions = pending.pop(index)
        np.testing.assert_array_equal(inputs["position_ids"], saved_positions)
        slot = int(inputs["batch_index"].item())
        token_positions = saved_positions[0] if model.uses_mrope else saved_positions
        inputs["hidden_states"][:] = (token_positions + 100 * slot)[..., None]
        inputs["logits"][:] = saved_positions.max()
        output_ids.remove(id(inputs["hidden_states"]))
        available.put(index)

    model = SimpleNamespace(
        last_decode=False,
        pending_prefill_batch_queues=deque(),
        dflash_disagg=True,
        disagg_producer_en=True,
        _dflash_pipeline_buffers=[],
        _dflash_pipeline_pending={},
        _dflash_prefill_hidden={},
        _prefill_hidden_scratch=np.zeros((1, 4, 3), dtype=np.float32),
        tlm_hidden_states_name="hidden_states",
        tlm_hidden_size=3,
        config=SimpleNamespace(get_text_config=lambda: SimpleNamespace(hidden_size=3)),
        prefill_num_logits_buffer={},
        prefill_seq_len=4,
        uses_mrope=False,
        pad=np.full(4, -1, dtype=np.int64),
        comp_ctx_lengths_prefill=None,
        use_async_scheduling=False,
        session=SimpleNamespace(
            prefill_num_execObj=2,
            input_names=[],
            output_names=["hidden_states", "logits"],
            prefill_available_exec_objs=available,
            np_run_pipeline=submit,
            complete_inf=complete,
        ),
    )
    model.complete_inf = MethodType(QaicCausalLM.complete_inf, model)
    return model, handoffs, pending, available


@pytest.mark.parametrize("length", [1, 4, 5, 10, 17])
def test_hybrid_pipeline_leaves_final_token_for_consumer(
    pipeline, connector_factory, length
):
    model, handoffs, pending, available = pipeline
    connector = connector_factory()
    request = SimpleNamespace(
        prompt_token_ids=list(range(length)),
        _all_token_ids=list(range(length)),
        num_prompt_tokens=length,
        max_tokens=1,
        kv_transfer_params={},
    )
    assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
    scheduled_length = request.num_prompt_tokens
    model.uses_mrope = True
    model.dflash_hybrid = True
    model.pad = np.full((4, 4), -1, dtype=np.int64)
    features = np.full((1, 1, length, 3), -999, dtype=np.float32)
    state = np.ones((1, 2, 3, 4), dtype=np.float32)
    QaicCausalLM._run_pipeline_prefill(
        model,
        np.array(request.prompt_token_ids),
        np.tile(np.arange(scheduled_length), (4, 1)),
        np.array([0]),
        np.array([scheduled_length]),
        Queue(),
        [[state, features]],
        [False],
        logits=np.empty((1, 1, 2)),
        num_prompt_tokens_prefill=np.array([scheduled_length]),
    )
    np.testing.assert_array_equal(features[0, 0, :-1, 0], np.arange(length - 1))
    assert np.all(features[0, 0, -1] == 0)
    assert handoffs[0][0] is state and len(handoffs[0]) == 1
    assert not pending and available.qsize() == 2


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("length", [1, 4, 5, 10, 17])
def test_context_pipeline_transfers_all_caches_without_hidden_buffers(
    pipeline, hybrid, length
):
    model, handoffs, pending, available = pipeline
    model.dflash_context_kv = True
    model.dflash_hybrid = hybrid
    model._prefill_hidden_scratch = None
    model.session.output_names = ["logits"]
    positions = []

    def submit(inputs, last_chunk, kv_cache_buffers):
        assert "hidden_states" not in inputs
        index = available.get_nowait()
        pending[index] = inputs
        positions.extend(inputs["position_ids"].reshape(-1).tolist())
        if last_chunk:
            handoffs.append(kv_cache_buffers)
        return index

    def complete(index, is_prefill):
        assert is_prefill
        inputs = pending.pop(index)
        inputs["logits"][:] = 1
        available.put(index)

    model.session.np_run_pipeline = submit
    model.session.complete_inf = complete
    model.is_pooling_model = False
    model._run_pipeline_prefill = MethodType(QaicCausalLM._run_pipeline_prefill, model)
    caches = [np.zeros((1, 2, length, 8), dtype=np.float32) for _ in range(6)]
    # A context producer has no decode-prefix buffers, including for hybrid targets.
    assert not hasattr(model, "_dflash_prefix_positions")
    QaicCausalLM.forward(
        model,
        np.arange(length),
        np.arange(length),
        np.array([0]),
        is_prompt=True,
        prefill_cum_sum=np.array([length]),
        kv_caches=[caches],
        prefill_is_partial=[False],
        logits=np.empty((1, 1, 2)),
        num_prompt_tokens_prefill=np.array([length]),
    )
    assert len(handoffs) == 1 and handoffs[0] is caches
    assert [p for p in positions if p >= 0] == list(range(length - int(hybrid)))
    assert not model._dflash_prefill_hidden and not model._dflash_pipeline_pending
    assert all(set(buffers) == {"logits"} for buffers in model._dflash_pipeline_buffers)
    assert not pending and available.qsize() == 2


def test_image_cursor_inputs_and_outputs_owned_per_pipeline_chunk(pipeline):
    model, _, _, _ = pipeline
    model.config.image_token_id = 999
    model.session.output_names.append("image_idx_output")
    submit = model.session.np_run_pipeline
    cursors, outputs = [], []

    def record(inputs, **kwargs):
        cursors.append(inputs["image_idx"])
        outputs.append(inputs["image_idx_output"])
        assert not np.shares_memory(inputs["image_idx"], inputs["image_idx_output"])
        return submit(inputs, **kwargs)

    model.session.np_run_pipeline = record
    ids = np.array([0, 999, 999, 3, 4, 5, 999, 7, 8, 9])
    QaicCausalLM._run_pipeline_prefill(
        model,
        ids,
        np.arange(10),
        np.array([0]),
        np.array([10]),
        Queue(),
        [[np.zeros((1, 1, 10, 2)), np.empty((1, 1, 10, 3))]],
        [False],
        mm_kwargs_list=[{"image_idx": np.zeros((1, 1), dtype=np.int64)}],
        logits=np.empty((1, 1, 2)),
        num_prompt_tokens_prefill=np.array([10]),
    )
    assert [cursor.item() for cursor in cursors] == [0, 2, 3]
    assert len({id(cursor) for cursor in cursors}) == 3
    assert len({id(output) for output in outputs}) == 2


def test_target_handoff_preserves_conv_and_recurrent_state():
    arrays = [np.ones((1, 2, 7, 4)), np.full((1, 3, 2, 4), 7), np.full((1, 4, 2, 2), 9)]
    kinds = [KVCacheKind.FA, KVCacheKind.LA_CONV, KVCacheKind.LA_RECURRENT]
    handoff = Mock()
    model = SimpleNamespace(
        dflash_disagg=True,
        include_sampler=False,
        kv_cache_info=[
            (a.shape, a.dtype, a.nbytes, kind)
            for a, kind in zip(arrays, kinds, strict=True)
        ],
        session=SimpleNamespace(
            set_data_for_kv_handoff=handoff,
            decode_buff_map={},
            _is_minimax_m3=False,
        ),
        decode_execObj_idx=0,
    )
    buffers = [[*arrays, np.empty((1, 1, 7, 3))]]
    QaicCausalLM._kv_handoff(model, [0], buffers)
    transferred = handoff.call_args.args[0]
    assert len(transferred) == 3
    assert all(a is b for a, b in zip(arrays, transferred, strict=True))


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("conv_rank", [3, 4])
def test_hybrid_cache_slices_match_only_their_own_binding(legacy, conv_rank):
    session = QAICInferenceSession.__new__(QAICInferenceSession)
    session._is_minimax_m3 = False
    session.use_legacy_slicing_spec = legacy
    prefix = "" if legacy else "vllmKvCache_"
    names = [
        f"{prefix}{kind}.{layer}_0"
        for kind in ("past_key", "past_value", "conv_state", "recurrent_state")
        for layer in (3, 30, 31)
    ]
    session.bindings = [
        SimpleNamespace(
            name=f"{name}_RetainedState",
            type=aicapi.FLOAT_16_TYPE,
            dims=[1] * (conv_rank if "conv_state" in name else 4),
        )
        for name in names
    ]
    specs = json.loads(session.get_json_for_full_kv_cache_slicing())["BufferSpecs"]
    assert len(specs) == len(names)
    for name, spec in zip(names, specs, strict=True):
        assert session._is_kv_cache_name(name)
        matches = [other for other in names if re.fullmatch(spec["Name"], other)]
        assert matches == [name]
        assert re.fullmatch(spec["Name"], f"{name}_RetainedState")
        assert len(spec["DimSpecs"]) == (conv_rank if "conv_state" in name else 4)
        assert spec["DimSpecs"][2]["start"] == ("ctx_start" if "past_" in name else 0)
    assert not session._is_kv_cache_name("hidden_states")
    assert not session._is_kv_cache_name("vision_embeds_RetainedState")
    if not legacy:
        assert not session._is_kv_cache_name("recurrent_state.3")


def run_prefill(model, slot, start, end, length, buffers):
    logits = np.zeros((1, 1, 2), dtype=np.float32)
    QaicCausalLM._run_pipeline_prefill(
        model,
        np.arange(start, end),
        np.arange(start, end),
        np.array([slot]),
        np.array([end - start]),
        Queue(),
        buffers,
        [end < length],
        logits=logits,
        num_prompt_tokens_prefill=np.array([length]),
    )
    return logits


@pytest.mark.parametrize("length", [1, 4, 5, 10, 17, 33])
def test_pipeline_handoff_contains_whole_prompt_and_excludes_padding(pipeline, length):
    model, handoffs, pending, available = pipeline
    kv = np.ones((1, 1, length, 2))
    hidden = np.full((1, 1, length, 3), -999, dtype=np.float32)
    logits = run_prefill(model, 1, 0, length, length, [[], [kv, hidden]])
    assert len(handoffs) == 1 and handoffs[0][0] is kv and len(handoffs[0]) == 1
    np.testing.assert_array_equal(hidden[0, 0, :, 0], np.arange(length) + 100)
    assert np.all(logits == length - 1)
    assert available.qsize() == 2 and not pending
    assert not model._dflash_prefill_hidden
    assert not model._dflash_pipeline_pending
    assert len(model._dflash_pipeline_buffers) == 2


def test_failed_completion_preserves_pending_features_and_buffers(
    pipeline, monkeypatch
):
    model, _, pending, available = pipeline
    hidden = np.full((1, 1, 3, 3), -999, dtype=np.float32)
    complete = model.session.complete_inf
    monkeypatch.setattr(
        model.session,
        "complete_inf",
        Mock(side_effect=RuntimeError("inference failed")),
    )
    with pytest.raises(RuntimeError, match="inference failed"):
        run_prefill(model, 0, 0, 3, 3, [[np.zeros((1, 1, 3, 2)), hidden]])
    assert len(model._dflash_pipeline_pending) == len(pending) == 1
    assert len(model._dflash_pipeline_buffers) == available.qsize() == 1
    assert np.all(hidden == -999)
    monkeypatch.setattr(model.session, "complete_inf", complete)
    model.complete_inf(next(iter(pending)), True)
    np.testing.assert_array_equal(hidden[0, 0, :, 0], np.arange(3))
    assert not model._dflash_pipeline_pending and not pending
    assert len(model._dflash_pipeline_buffers) == available.qsize() == 2


@pytest.mark.parametrize("dflash,is_prefill", [(False, True), (True, False)])
def test_other_completions_do_not_consume_pipeline_features(
    pipeline, monkeypatch, dflash, is_prefill
):
    model, _, _, _ = pipeline
    model.dflash_disagg = dflash
    marker = object()
    model._dflash_pipeline_pending[0] = marker
    complete = Mock()
    monkeypatch.setattr(model.session, "complete_inf", complete)
    model.complete_inf(0, is_prefill)
    complete.assert_called_once_with(0, is_prefill)
    assert model._dflash_pipeline_pending[0] is marker


def test_prefill_completion_without_pipeline_features(pipeline, monkeypatch):
    model, _, _, _ = pipeline
    complete = Mock()
    monkeypatch.setattr(model.session, "complete_inf", complete)
    model.complete_inf(0, True)
    complete.assert_called_once_with(0, True)
    assert not model._dflash_pipeline_pending
    assert not model._dflash_pipeline_buffers


def test_partial_scheduler_steps_do_not_publish_or_lose_features(pipeline):
    model, handoffs, _, _ = pipeline
    run_prefill(model, 0, 0, 4, 11, [[]])
    run_prefill(model, 0, 4, 8, 11, [[]])
    assert not handoffs
    np.testing.assert_array_equal(model._dflash_prefill_hidden[0][:8, 0], np.arange(8))
    hidden = np.full((1, 1, 11, 3), -999, dtype=np.float32)
    run_prefill(model, 0, 8, 11, 11, [[np.zeros((1, 1, 11, 2)), hidden]])
    np.testing.assert_array_equal(hidden[0, 0, :, 0], np.arange(11))
    assert not model._dflash_prefill_hidden


def test_reused_slot_replaces_cancelled_prompt_features(pipeline):
    model, _, _, _ = pipeline
    run_prefill(model, 0, 0, 4, 17, [[]])
    old = model._dflash_prefill_hidden[0]
    run_prefill(model, 0, 0, 4, 9, [[]])
    assert model._dflash_prefill_hidden[0] is not old
    assert model._dflash_prefill_hidden[0].shape == (9, 3)


def test_interleaved_request_slots_keep_independent_prompt_features(pipeline):
    model, _, _, _ = pipeline
    run_prefill(model, 1, 0, 4, 7, [[], []])
    run_prefill(model, 0, 0, 4, 9, [[], []])
    hidden_a = np.zeros((1, 1, 7, 3), dtype=np.float32)
    hidden_b = np.zeros((1, 1, 9, 3), dtype=np.float32)
    buffers = [[None, hidden_b], [None, hidden_a]]
    run_prefill(model, 1, 4, 7, 7, buffers)
    run_prefill(model, 0, 4, 9, 9, buffers)
    np.testing.assert_array_equal(hidden_a[0, 0, :, 0], np.arange(7) + 100)
    np.testing.assert_array_equal(hidden_b[0, 0, :, 0], np.arange(9))


@pytest.fixture
def prompt_proposer():
    proposer = QaicDFlashProposer.__new__(QaicDFlashProposer)
    proposer.hidden_size = 3
    proposer.tlm_prefill_seq_len = 8
    proposer._prefill_pending = []
    return proposer


@pytest.mark.parametrize("length", [1, 4, 5, 13, 33, 129])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_received_prompt_is_owned_before_shared_memory_release(
    prompt_proposer, length, dtype
):
    features = np.arange(length * 3, dtype=dtype).reshape(1, 1, length, 3)
    logits = np.arange(32).reshape(1, 4, 8)
    prompt_proposer.queue_prefill("r", 0, features[0, 0], length, logits[:, :1])
    pending = prompt_proposer._prefill_pending[0]
    owned = pending["target_hidden"]
    assert len(owned) == -(-length // 8)
    for chunk in owned:
        assert chunk.shape == (1, 8, 3)
        assert chunk.dtype == dtype
        assert not np.shares_memory(chunk, features)
    joined = np.concatenate(owned, axis=1)[0]
    np.testing.assert_array_equal(joined[:length], features[0, 0])
    assert np.all(joined[length:] == 0)
    features[:] = -999
    assert np.all(joined >= 0)
    np.testing.assert_array_equal(pending["prefill_cum_sum"], [length])
    np.testing.assert_array_equal(pending["prefill_positions"], np.arange(length))
    np.testing.assert_array_equal(pending["last_chunk_logits"], logits[:, :1])


def test_prefill_queue_preserves_request_and_cache_slot_order(prompt_proposer):
    lengths = [9, 5]
    features = [
        np.full((1, 1, n, 3), value, dtype=np.float32)
        for n, value in zip(lengths, [7, 11], strict=True)
    ]
    logits = np.arange(96).reshape(3, 4, 8)
    for i, (req_id, slot, length) in enumerate(
        zip(["a", "b"], [2, 0], lengths, strict=True)
    ):
        prompt_proposer.queue_prefill(
            req_id, slot, features[i][0, 0], length, logits[i + 1 : i + 2, :1]
        )
    pending = prompt_proposer._prefill_pending
    assert [p["req_id"] for p in pending] == ["a", "b"]
    assert [p["batch_indices"].item() for p in pending] == [2, 0]
    assert [len(p["target_hidden"]) for p in pending] == [2, 1]
    for i, p in enumerate(pending):
        np.testing.assert_array_equal(p["prefill_positions"], np.arange(lengths[i]))
        np.testing.assert_array_equal(p["last_chunk_logits"], logits[i + 1 : i + 2, :1])
    assert np.all(pending[0]["target_hidden"][0] == 7)
    assert np.all(pending[1]["target_hidden"][0][0, :5] == 11)


@pytest.mark.parametrize("shape", [(0, 3), (3, 3), (5, 2)])
def test_prefill_queue_rejects_invalid_prompt_features(prompt_proposer, shape):
    with pytest.raises(ValueError, match="DFlash"):
        prompt_proposer.queue_prefill("r", 0, np.zeros(shape), 5, np.zeros((1, 1, 8)))
    assert not prompt_proposer._prefill_pending


def test_finished_draft_requests_use_normal_batch_gc():
    proposer = QaicDFlashProposer.__new__(QaicDFlashProposer)
    proposer._req_state = {"decode": object(), "old": object()}
    proposer._gc_finished_reqs({"decode"})
    assert set(proposer._req_state) == {"decode"}


@pytest.mark.parametrize("dflash", [False, True])
def test_prompt_features_are_not_bound_as_hardware_kv(dflash):
    kv = np.ones((1, 2, 7, 4))
    features = np.zeros((1, 1, 7, 3))
    handoff = Mock()
    model = SimpleNamespace(
        dflash_disagg=dflash,
        include_sampler=False,
        kv_cache_info=[((1, 2, 16, 4), np.float32, 512, KVCacheKind.FA)],
        session=SimpleNamespace(
            set_data_for_kv_handoff=handoff,
            decode_buff_map={},
            _is_minimax_m3=False,
        ),
        decode_execObj_idx=0,
    )
    buffers = [[kv, features] if dflash else [kv]]
    QaicCausalLM._kv_handoff(model, [0], buffers)
    assert len(handoff.call_args.args[0]) == 1
    assert handoff.call_args.args[0][0] is kv
    if dflash:
        assert buffers[0][-1] is features


@pytest.mark.parametrize("kind", [KVCacheKind.FA, KVCacheKind.MSA, KVCacheKind.INDEX])
def test_non_dflash_handoff_preserves_main_resharding(kind):
    kv = np.arange(7, dtype=np.float32).reshape(1, 1, 7, 1)
    handoff, slicing = Mock(), Mock(return_value="resharded-spec")
    model = SimpleNamespace(
        dflash_disagg=False,
        include_sampler=False,
        index_block_size=2,
        kv_cache_info=[((1, 2, 8, 1), np.float32, 64, kind)],
        session=SimpleNamespace(
            set_data_for_kv_handoff=handoff,
            build_slicing_spec_handle_from_buffers=slicing,
            decode_buff_map=[("cache", 0)],
            _is_minimax_m3=True,
        ),
        decode_execObj_idx=0,
    )
    buffers = [[kv]]
    QaicCausalLM._kv_handoff(model, [0], buffers)
    expected = (
        [[0, 1, 4, 5], [2, 3, 6, 0]]
        if kind == KVCacheKind.INDEX
        else [[0, 2, 4, 6], [1, 3, 5, 0]]
    )
    np.testing.assert_array_equal(buffers[0][0][0, :, :, 0], expected)
    assert handoff.call_args.args[0][0] is buffers[0][0]
    assert slicing.call_args.args[0]["cache"] is buffers[0][0]
    assert handoff.call_args.kwargs["slicing_spec_handle"] == "resharded-spec"


@pytest.fixture
def platform_config(monkeypatch):
    monkeypatch.setattr(QaicPlatform, "is_aot", True)
    mm_config = SimpleNamespace(mm_processor_cache_gb=4, mm_processor_kwargs={})
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="dflash",
            max_num_new_slots_for_drafting=16,
            uses_dynamic_speculative_decoding=lambda: False,
        ),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="future_dense"),
            is_multimodal_model=False,
            is_moe=False,
            is_hybrid=False,
            is_attention_free=False,
            enforce_eager=False,
            max_model_len=4096,
            runner_type="generate",
            multimodal_config=mm_config,
            get_multimodal_config=lambda: mm_config,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="QaicConnector", kv_role="kv_producer"
        ),
        ec_transfer_config=None,
        scheduler_config=SimpleNamespace(
            async_scheduling=False,
            enable_chunked_prefill=True,
            max_num_seqs=4,
            max_num_batched_tokens=512,
            long_prefill_token_threshold=128,
            max_num_scheduled_tokens=999,
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        device_config=SimpleNamespace(device_type="cpu"),
        parallel_config=SimpleNamespace(worker_cls="auto", world_size=1),
        additional_config={
            "override_qaic_config": {"prefill_seq_len": 128, "stages": 2}
        },
        lora_config=None,
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
    )


@pytest.mark.parametrize(
    "section,field,value,message",
    [
        ("model_config", "is_moe", True, "dense attention"),
        ("model_config", "is_hybrid", True, "dense attention"),
        ("model_config", "is_attention_free", True, "dense attention"),
        (
            "kv_transfer_config",
            "kv_connector",
            "QaicLMCacheConnectorV1",
            "QaicConnector",
        ),
    ],
)
def test_disaggregation_rejects_unsupported_configuration(
    platform_config, section, field, value, message
):
    setattr(getattr(platform_config, section), field, value)
    with pytest.raises(ValueError, match=message):
        QaicPlatform.check_and_update_config(platform_config)


@pytest.mark.parametrize("model_type", ["qwen3", "qwen3_5", "qwen3_5_moe"])
def test_disaggregation_uses_common_aot_sync_fallback(platform_config, model_type):
    cfg = platform_config
    cfg.model_config.hf_config.model_type = model_type
    cfg.model_config.is_multimodal_model = model_type != "qwen3"
    cfg.model_config.is_hybrid = model_type != "qwen3"
    cfg.model_config.is_moe = model_type == "qwen3_5_moe"
    cfg.scheduler_config.async_scheduling = True
    QaicPlatform.check_and_update_config(cfg)
    assert cfg.scheduler_config.async_scheduling is False


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("ccl_enabled", True, "CCL"),
        ("comp_ctx_lengths_prefill", [128], "CCL"),
        ("comp_ctx_lengths_decode", [128], "CCL"),
    ],
)
def test_disaggregation_rejects_invalid_compile_options(
    platform_config, key, value, message
):
    platform_config.additional_config["override_qaic_config"][key] = value
    with pytest.raises(ValueError, match=message):
        QaicPlatform.check_and_update_config(platform_config)


@pytest.mark.parametrize(
    "model_type", ["qwen3", "llama", "future_dense", "qwen3_5", "qwen3_5_moe"]
)
@pytest.mark.parametrize("threshold", [0, 128])
@pytest.mark.parametrize(
    "role,pp,bs,ctx",
    [
        ("kv_producer", 1, 1, 4096),
        ("kv_producer", 2, 1, 4096),
        ("kv_producer", 2, 2, 4096),
        ("kv_producer", 4, 4, 256),
        ("kv_consumer", 1, 4, 4096),
        ("kv_consumer", 1, 8, 4096),
    ],
)
def test_dense_model_names_do_not_limit_pipeline_or_batching(
    platform_config, model_type, threshold, role, pp, bs, ctx
):
    cfg = platform_config
    cfg.model_config.hf_config.model_type = model_type
    cfg.model_config.is_multimodal_model = model_type in {"qwen3_5", "qwen3_5_moe"}
    cfg.model_config.is_hybrid = cfg.model_config.is_multimodal_model
    cfg.model_config.is_moe = model_type == "qwen3_5_moe"
    cfg.model_config.max_model_len = ctx
    cfg.kv_transfer_config.kv_role = role
    cfg.scheduler_config.max_num_seqs = bs
    cfg.scheduler_config.long_prefill_token_threshold = threshold
    cfg.additional_config["override_qaic_config"]["stages"] = pp
    QaicPlatform.check_and_update_config(cfg)
    budget = (
        min(ctx, 128 * (pp + 1)) + 16 * bs
        if role == "kv_producer" and pp > 1
        else min(bs * 144, 512)
    )
    assert cfg.scheduler_config.max_num_batched_tokens == budget
    assert cfg.scheduler_config.max_num_scheduled_tokens is None
    assert cfg.scheduler_config.long_prefill_token_threshold == threshold


def test_dflash_consumer_does_not_add_pipeline_stages(platform_config):
    platform_config.kv_transfer_config.kv_role = "kv_consumer"
    cfg = platform_config.additional_config["override_qaic_config"]
    del cfg["stages"]
    QaicPlatform.check_and_update_config(platform_config)
    assert "stages" not in cfg


def test_dflash_uses_common_prefix_cache_and_multimodal_checks(platform_config):
    platform_config.cache_config.enable_prefix_caching = True
    with pytest.raises(ValueError, match="enable_prefix_caching=False"):
        QaicPlatform.check_and_update_config(platform_config)
    platform_config.cache_config.enable_prefix_caching = False
    platform_config.model_config.is_multimodal_model = True
    with pytest.raises(ValueError, match="multimodal speculative"):
        QaicPlatform.check_and_update_config(platform_config)


@pytest.mark.parametrize("method", [None, "ngram", "draft_model", "suffix"])
def test_dflash_guards_do_not_restrict_other_methods(platform_config, method):
    platform_config.speculative_config = (
        SimpleNamespace(method=method, uses_dynamic_speculative_decoding=lambda: False)
        if method
        else None
    )
    platform_config.model_config.is_moe = True
    platform_config.model_config.is_hybrid = True
    platform_config.additional_config["override_qaic_config"]["ccl_enabled"] = True
    QaicPlatform.check_and_update_config(platform_config)


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("has_cache", [False, True])
@pytest.mark.parametrize("native_heads", [1, 2])
@pytest.mark.parametrize(
    "model_type", ["qwen3", "llama", "qwen3_vl", "qwen3_5", "qwen3_5_moe"]
)
def test_completed_prompt_buffer_registered_only_for_dflash(
    monkeypatch, role, model_type, has_cache, native_heads
):
    from vllm_qaic.model_loader import qaic
    from vllm_qaic.worker import model_runner

    kv_info = [((1, 2, 128, 4), np.dtype("float16"), 2048, KVCacheKind.FA)]
    native_info = [
        ((1, native_heads, 128, 4), np.dtype("float16"), 2048, KVCacheKind.FA)
    ]
    model = SimpleNamespace(
        disagg_serving_en=True,
        dflash_disagg=True,
        kv_cache_info=kv_info if has_cache else [],
        native_kv_cache_info=native_info if has_cache else [],
        config=SimpleNamespace(
            model_type=model_type,
            get_text_config=lambda: SimpleNamespace(hidden_size=8),
        ),
        ctx_len=128,
        tlm_hidden_states_name="hidden_states",
        tlm_hidden_size=8,
        decode_ks=[15],
        prefill_seq_len=32,
        get_io_shape_and_dtype=lambda *a, **kw: ([1, 32, 8], np.dtype("float16"), 512),
    )
    draft = SimpleNamespace(load_model=Mock()) if role == "kv_consumer" else None
    runner = SimpleNamespace(
        is_kv_consumer=role == "kv_consumer",
        model_config=SimpleNamespace(model="target"),
        num_spec_tokens=15,
        speculative_config=SimpleNamespace(
            use_dflash=lambda: True, uses_draft_model=lambda: False
        ),
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector="QaicConnector")
        ),
        drafter=draft,
        lora_config=None,
        _setup_dflash_hidden_capture=Mock(),
    )
    load_model = Mock(return_value=model)
    monkeypatch.setattr(qaic, "load_qaic_model", load_model)
    monkeypatch.setattr(
        model_runner, "set_current_vllm_config", lambda _: nullcontext()
    )
    if not has_cache:
        with pytest.raises(ValueError, match="no recognized KV handoff"):
            QaicModelRunnerAoT.load_model(runner)
        if draft:
            draft.load_model.assert_not_called()
        return
    QaicModelRunnerAoT.load_model(runner)
    load_model.assert_called_once_with(
        runner.vllm_config, "target", raise_on_compile_complete=role == "kv_producer"
    )
    assert len(kv_info) == 1 and len(runner.kv_cache_info) == 2
    assert len(model.native_kv_cache_info) == 1
    assert runner.native_kv_cache_info[:-1] == native_info
    assert runner.native_kv_cache_info[-1] == runner.kv_cache_info[-1]
    assert runner.kv_cache_info[-1] == (
        (1, 1, 128, 8),
        np.dtype("float16"),
        2048,
        KVCacheKind.FA,
    )
    assert runner._setup_dflash_hidden_capture.call_count == (role == "kv_consumer")
    if draft:
        draft.load_model.assert_called_once()
        assert draft.tlm_prefill_seq_len == model.prefill_seq_len


@pytest.mark.parametrize("method", ["dflash", "draft_model"])
@pytest.mark.parametrize("draft_error", [QaicCompilationComplete, ValueError])
def test_compile_only_finishes_dlm_before_exit(monkeypatch, method, draft_error):
    from vllm_qaic.model_loader import qaic
    from vllm_qaic.worker import model_runner

    target = SimpleNamespace(
        disagg_serving_en=False, decode_ks=[15], prefill_seq_len=128
    )
    load_model = Mock(return_value=target)
    monkeypatch.setattr(qaic, "load_qaic_model", load_model)
    monkeypatch.setattr(
        model_runner, "set_current_vllm_config", lambda _: nullcontext()
    )
    draft = SimpleNamespace(load_model=Mock(side_effect=draft_error))
    runner = SimpleNamespace(
        is_kv_consumer=True,
        model_config=SimpleNamespace(model="target"),
        num_spec_tokens=15,
        speculative_config=SimpleNamespace(
            use_dflash=lambda: method == "dflash",
            uses_draft_model=lambda: method == "draft_model",
        ),
        vllm_config=SimpleNamespace(kv_transfer_config=None),
        drafter=draft,
        lora_config=None,
        _setup_dflash_hidden_capture=Mock(),
    )
    with pytest.raises(draft_error):
        QaicModelRunnerAoT.load_model(runner)
    load_model.assert_called_once_with(
        runner.vllm_config, "target", raise_on_compile_complete=False
    )
    draft.load_model.assert_called_once()
    if method == "dflash":
        assert draft.tlm_prefill_seq_len == target.prefill_seq_len
    runner._setup_dflash_hidden_capture.assert_not_called()


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("pp,bs", [(1, 1), (1, 4), (2, 4)])
def test_example_uses_unchanged_launcher(monkeypatch, reuse, pp, bs):
    launcher = pytest.importorskip("qaic_disagg.__main__")
    from qaic_disagg.utils import run_args_vllm_serve
    from transformers import AutoConfig

    script = Path(__file__).resolve().parents[3] / "examples/qaic_spd_dflash_disagg.py"
    args = [
        str(script),
        "--prefill-pipeline-parallel-size",
        str(pp),
        "--decode-max-num-seqs",
        str(bs),
    ]
    if reuse:
        args += [
            "--prefill-qpc",
            "/prefill/qpc",
            "--decode-qpc",
            "/decode/qpc",
            "--dlm-qpc",
            "/draft/qpc",
        ]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(
        AutoConfig,
        "from_pretrained",
        lambda *a, **k: SimpleNamespace(block_size=16, model_type="qwen3"),
    )
    captured = []
    monkeypatch.setattr(
        "os.execv", lambda executable, command: captured.extend(command)
    )
    runpy.run_path(str(script), run_name="__main__")
    manager = object.__new__(launcher.QaicDisaggJobManager)
    manager.started_exit = True
    manager.skip_prefill = False
    manager.args = launcher.get_parser().parse_args(captured[3:])
    for role in ("prefill", "decode"):
        worker_args = manager.get_args(0, role)
        command = run_args_vllm_serve(
            worker_args,
            role,
            "QaicConnector",
            False,
            kv_rank=0,
            kv_ip="127.0.0.1",
            kv_port=9224,
        )
        spec = json.loads(command[command.index("--speculative-config") + 1])
        extra = json.loads(command[command.index("--additional-config") + 1])
        assert command.count("--additional-config") == 1
        assert spec == {
            "method": "dflash",
            "model": "z-lab/Qwen3-8B-DFlash-b16",
            "num_speculative_tokens": 15,
        }
        assert extra["override_qaic_config"]["prefill_only"] == (role == "prefill")
        assert extra["override_qaic_config"]["split_model_io"] is True
        assert "split_retained_state_io" not in extra["override_qaic_config"]
        assert worker_args.max_num_seqs == (1 if role == "prefill" else bs)
        if role == "decode":
            draft = extra["draft_override_qaic_config"]
            assert draft["device_group"] == [8, 9, 10, 11]
            assert draft["prefill_seq_len"] == 16
            assert draft.get("qpc_path") == ("/draft/qpc" if reuse else None)
        else:
            assert "draft_override_qaic_config" not in extra
            assert extra["override_qaic_config"]["stages"] == pp


@pytest.mark.parametrize(
    "model_type", ["qwen3", "llama", "qwen3_vl", "qwen3_5", "qwen3_5_moe"]
)
@pytest.mark.parametrize(
    "role,stages",
    [("kv_producer", 1), ("kv_producer", 2), ("kv_consumer", 1), (None, 1)],
)
@pytest.mark.parametrize(
    "io_config",
    [
        {},
        {"split_model_io": True},
        {"split_retained_state_io": True},
        {"split_model_io": False, "split_retained_state_io": False},
    ],
)
@pytest.mark.parametrize("dflash2", [False, True])
def test_compile_preserves_dflash_features_and_launcher_io(
    monkeypatch, model_type, role, stages, io_config, dflash2
):
    from vllm_qaic.model_loader import qaic

    is_vlm = model_type in {"qwen3_vl", "qwen3_5", "qwen3_5_moe"}
    hybrid = model_type in {"qwen3_5", "qwen3_5_moe"}
    block_size = 8 if dflash2 else 16
    layer_ids = [0, 2] if dflash2 else [1, 3]
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            quantization=None,
            max_model_len=4096,
            runner_type="generate",
            is_multimodal_model=is_vlm,
            hf_config=SimpleNamespace(
                model_type=model_type,
                num_attention_heads=32,
                num_key_value_heads=8,
                vision_config=SimpleNamespace(image_size=448) if is_vlm else None,
            ),
            multimodal_config=SimpleNamespace(mm_processor_kwargs={}),
        ),
        cache_config=SimpleNamespace(
            cache_dtype="auto", num_cpu_blocks=4, enable_prefix_caching=False
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        additional_config={
            "device_group": [0, 1, 2, 3],
            "override_qaic_config": {
                "num_cores": 8,
                "stages": stages,
                **io_config,
            },
            "dflash_cfg": {
                "is_dflash2": dflash2,
                "block_size": block_size,
                "target_layer_ids": layer_ids,
                "dlm_repo": "draft",
                "tlm_repo": "target",
                "tlm_model_type": model_type,
            },
        },
        speculative_config=SimpleNamespace(
            method="dflash", num_speculative_tokens=block_size - 1
        ),
        kv_transfer_config=SimpleNamespace(kv_role=role) if role else None,
        lora_config=None,
    )
    monkeypatch.setattr(
        qaic, "QAIC_DEVICE_CONFIG", {"default": {}, "target": {}, "draft": {}}
    )
    compiled = qaic._get_qaic_compile_config(config, "target")
    assert compiled.qaic_config["target_layer_ids"] == layer_ids
    assert compiled.qaic_config["dflash_dlm_repo"] == "draft"
    assert compiled.qaic_config.get("dflash2_checkpoint") == (
        "draft" if dflash2 else None
    )
    assert "replicate_kv_heads" not in compiled.qaic_config
    assert compiled.cfg["prefill_only"] == (
        True if hybrid or role == "kv_producer" else False if role else None
    )
    assert compiled.num_logits_to_keep == (1 if role == "kv_producer" else block_size)
    expected_io = io_config
    if is_vlm:
        expected_io = (
            {"split_model_io": True}
            if role == "kv_producer" and stages > 1
            else {"split_retained_state_io": True}
            if role
            else {**io_config, "split_model_io": True}
        )
        assert compiled.cfg["skip_vision"]
        assert "vision_size" not in compiled.cfg
        assert "num_speculative_tokens" not in compiled.cfg
    if hybrid:
        assert compiled.cfg["dflash_block_size"] == block_size
        assert compiled.cfg.get("enable_chunking", False) == (
            model_type == "qwen3_5_moe"
        )
    assert "dflash_context_kv" not in compiled.qaic_config
    assert {
        key: compiled.cfg[key]
        for key in ("split_model_io", "split_retained_state_io")
        if key in compiled.cfg
    } == expected_io


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
@pytest.mark.parametrize("thinking", [None, False, True])
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("dflash2", [False, True])
@pytest.mark.parametrize("context_kv", [None, False, True])
def test_vlm_example_forwards_vision_and_separate_dlm_prefill(
    monkeypatch, model_type, thinking, reuse, dflash2, context_kv
):
    launcher = pytest.importorskip("qaic_disagg.__main__")
    from qaic_disagg.utils import run_args_vllm_serve
    from transformers import AutoConfig

    script = Path(__file__).resolve().parents[3] / "examples/qaic_spd_dflash_disagg.py"
    argv = [
        str(script),
        "--model",
        "target",
        "--draft-model",
        "draft",
        "--vision-devices",
        "12,13,14,15",
        "--tlm-cores",
        "8",
        "--dlm-cores",
        "4",
        "--vision-cores",
        "4",
    ]
    if thinking is not None:
        argv += ["--enable-thinking" if thinking else "--disable-thinking"]
    if context_kv is not None:
        argv += ["--dflash-context-kv" if context_kv else "--no-dflash-context-kv"]
    if reuse:
        argv += [
            "--prefill-qpc",
            "/prefill/qpc",
            "--decode-qpc",
            "/decode/qpc",
            "--dlm-qpc",
            "/draft/qpc",
            "--vision-qpc",
            "/vision/qpc",
        ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        AutoConfig,
        "from_pretrained",
        lambda name, **kw: SimpleNamespace(model_type=model_type, vision_config={})
        if name == "target"
        else SimpleNamespace(
            architectures=["DFlash2DraftModel" if dflash2 else "DFlashDraftModel"],
            block_size=8 if dflash2 else 16,
        ),
    )
    captured = []
    monkeypatch.setattr(
        "os.execv", lambda executable, command: captured.extend(command)
    )
    runpy.run_path(str(script), run_name="__main__")
    manager = object.__new__(launcher.QaicDisaggJobManager)
    manager.started_exit = True
    manager.skip_prefill = False
    manager.args = launcher.get_parser().parse_args(captured[3:])
    assert manager.args.mm_processor_kwargs == {
        "min_pixels": 448**2,
        "max_pixels": 448**2,
    }
    assert manager.args.default_chat_template_kwargs == {
        "enable_thinking": not dflash2 if thinking is None else thinking
    }
    for role in ("prefill", "decode", "encode"):
        worker_args = manager.get_args(0, role)
        command = run_args_vllm_serve(
            worker_args,
            role,
            "QaicConnector",
            role == "encode",
            kv_rank=0,
            kv_ip="127.0.0.1",
            kv_port=9224,
            ec_connector="QaicECConnector",
            ec_enabled=True,
            ec_rank=0 if role == "encode" else 1,
            ec_ip="127.0.0.1",
            ec_port=9225,
        )
        extra = json.loads(command[command.index("--additional-config") + 1])
        override = extra["override_qaic_config"]
        assert override["num_cores"] == (4 if role == "encode" else 8)
        assert override.get("qpc_path") == (
            f"/{'vision' if role == 'encode' else role}/qpc" if reuse else None
        )
        if role != "encode":
            assert override["skip_vision"]
            assert override.get("qaic_config", {}).get("dflash_context_kv", False) == (
                context_kv is not False
            )
            assert override["pretrained_extra_args"] == {"continuous_batching": False}
            spec = json.loads(command[command.index("--speculative-config") + 1])
            assert spec == {
                "method": "dflash",
                "model": "draft",
                "num_speculative_tokens": 7 if dflash2 else 15,
            }
        if role == "decode":
            draft = extra["draft_override_qaic_config"]
            assert draft["num_cores"] == 4
            assert draft["prefill_seq_len"] == (8 if dflash2 else 16)
            assert draft["device_group"] == [8, 9, 10, 11]
            assert draft.get("qaic_config", {}).get("dflash_target_seq_len") == (
                (8 if dflash2 else 16) if context_kv is not False else None
            )
        else:
            assert "draft_override_qaic_config" not in extra


@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
@pytest.mark.parametrize("context_kv", [False, True])
@pytest.mark.parametrize("mdp", [None, False, True])
def test_example_mdp_override_is_prefill_only(monkeypatch, model_type, context_kv, mdp):
    from transformers import AutoConfig

    script = Path(__file__).resolve().parents[3] / "examples/qaic_spd_dflash_disagg.py"
    argv = [str(script), "--model", "target", "--draft-model", "draft"]
    argv.append("--dflash-context-kv" if context_kv else "--no-dflash-context-kv")
    if mdp is not None:
        argv.append("--prefill-mxint8-mdp-io" if mdp else "--no-prefill-mxint8-mdp-io")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        AutoConfig,
        "from_pretrained",
        lambda name, **kw: SimpleNamespace(model_type=model_type)
        if name == "target"
        else SimpleNamespace(architectures=["DFlashDraftModel"], block_size=16),
    )
    launch = Mock()
    monkeypatch.setattr("os.execv", launch)
    runpy.run_path(str(script), run_name="__main__")
    command = launch.call_args.args[1]
    prefill = json.loads(command[command.index("--prefill-override-qaic-config") + 1])
    decode = json.loads(command[command.index("--decode-override-qaic-config") + 1])
    spec = json.loads(command[command.index("--decode-speculative-config") + 1])
    draft = spec["draft_override_qaic_config"]
    assert ("allow_mxint8_mdp_io" in prefill) == (mdp is not None or context_kv)
    assert prefill.get("allow_mxint8_mdp_io") is (
        False if mdp is None and context_kv else mdp
    )
    assert "allow_mxint8_mdp_io" not in decode
    assert "allow_mxint8_mdp_io" not in draft
    for config in (prefill, decode, draft):
        assert config["mxint8_kv_cache"] is True
        assert config["mxfp6_matmul"] is True


@pytest.mark.parametrize(
    "model_type", ["qwen3", "llama", "qwen3_5", "qwen3_5_moe", "qwen3_vl", "gemma4"]
)
@pytest.mark.parametrize("context_kv", [None, False, True])
@pytest.mark.parametrize("dflash2", [False, True])
def test_example_context_default_preserves_unsupported_targets(
    monkeypatch, model_type, context_kv, dflash2
):
    from transformers import AutoConfig

    script = Path(__file__).resolve().parents[3] / "examples/qaic_spd_dflash_disagg.py"
    argv = [str(script), "--model", "target", "--draft-model", "draft"]
    if context_kv is not None:
        argv.append("--dflash-context-kv" if context_kv else "--no-dflash-context-kv")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        AutoConfig,
        "from_pretrained",
        lambda name, **kw: SimpleNamespace(model_type=model_type)
        if name == "target"
        else SimpleNamespace(
            architectures=["DFlash2DraftModel" if dflash2 else "DFlashDraftModel"],
            block_size=8,
        ),
    )
    launch = Mock()
    monkeypatch.setattr("os.execv", launch)
    supported = model_type in {"qwen3", "llama", "qwen3_5", "qwen3_5_moe"}
    if context_kv and not supported:
        with pytest.raises(SystemExit, match="2"):
            runpy.run_path(str(script), run_name="__main__")
        launch.assert_not_called()
        return
    runpy.run_path(str(script), run_name="__main__")
    command = launch.call_args.args[1]
    for role in ("prefill", "decode"):
        options = json.loads(
            command[command.index(f"--{role}-override-qaic-config") + 1]
        )
        assert options.get("qaic_config", {}).get("dflash_context_kv", False) == (
            supported if context_kv is None else context_kv
        )


def test_disagg_example_supports_dflash2_without_vision(monkeypatch):
    from transformers import AutoConfig

    script = Path(__file__).resolve().parents[3] / "examples/qaic_spd_dflash_disagg.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--model", "target"])
    monkeypatch.setattr(
        AutoConfig,
        "from_pretrained",
        lambda name, **kw: SimpleNamespace(model_type="qwen3_5")
        if name == "target"
        else SimpleNamespace(
            architectures=["DFlash2DraftModel"], dflash_config={"block_size": 8}
        ),
    )
    launch = Mock()
    monkeypatch.setattr("os.execv", launch)
    runpy.run_path(str(script), run_name="__main__")
    launch.assert_called_once()
    command = launch.call_args.args[1]
    assert "--encode-device-group" not in command
    spec = json.loads(command[command.index("--speculative-config") + 1])
    assert spec["method"] == "dflash"
    assert spec["num_speculative_tokens"] == 7
    assert json.loads(command[command.index("--default-chat-template-kwargs") + 1]) == {
        "enable_thinking": False
    }
