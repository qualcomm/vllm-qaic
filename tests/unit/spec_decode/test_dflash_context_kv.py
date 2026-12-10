# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
"""Context-KV handoff and producer-only graph selection."""

from queue import Queue
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from vllm_qaic.spec_decode.dflash_draft_model import QaicDFlashProposer
from vllm_qaic.model_loader import qaic_session_np
from vllm_qaic.model_loader.qaic import QaicCausalLM
from vllm_qaic.utils.qaic_utils import KVCacheKind
from vllm_qaic.utils.qaic_utils import _clean_config


@pytest.mark.parametrize(
    "consumer,num_decodes,num_reqs",
    [(False, 0, 2), (False, 1, 2), (True, 0, 1), (True, 0, 4), (True, 1, 4)],
)
def test_hybrid_replay_includes_transferred_final_prompt_token(
    consumer, num_decodes, num_reqs
):
    from vllm_qaic.model_loader.qaic_multimodal import QaicMultiModal
    from vllm_qaic.worker.model_runner import QaicExecuteModelState, QaicModelRunnerAoT

    executed = num_reqs if consumer else num_decodes
    slots = np.array([3, 1, 0, 2])[:executed]
    ids = np.arange(4 * 32).reshape(4, 32)
    positions = np.tile(np.arange(32), (4, 4, 1))
    model = SimpleNamespace(
        dflash_hybrid=True,
        include_sampler=False,
        _dflash_decode_slots=slots if executed else None,
        active_k=15,
        max_decode_tokens=16,
        decode_batch_inputs_by_k={15: {"input_ids": ids, "position_ids": positions}},
        _dflash_prefix_ids=np.zeros((4, 16), dtype=np.int64),
        _dflash_prefix_positions=np.full((4, 4, 16), -1, dtype=np.int64),
    )
    model.queue_dflash_prefix = Mock(
        side_effect=lambda values: QaicMultiModal.queue_dflash_prefix(model, values)
    )
    sampled = [[100 + row] * (2 if row < num_decodes else 1) for row in range(num_reqs)]
    scheduler = SimpleNamespace(total_num_scheduled_tokens=num_reqs)
    state = QaicExecuteModelState(
        scheduler,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        executed,
        None,
        None,
    )
    runner = SimpleNamespace(
        kv_connector_output=None,
        use_async_scheduling=False,
        is_kv_producer=False,
        is_kv_consumer=consumer,
        num_decodes=num_decodes,
        execute_model_state=state,
        _sample=Mock(return_value=None),
        input_batch=SimpleNamespace(
            prev_sampled_token_ids=None, sampling_metadata=None, num_reqs=num_reqs
        ),
        speculative_config=SimpleNamespace(use_dflash=lambda: True),
        num_spec_tokens=15,
        effective_drafter_max_model_len=1024,
        _bookkeeping_sync=Mock(return_value=(0, None, None, sampled, {}, [], {}, [])),
        model=model,
        batch_indices=slots,
        _tlm_hidden_buf=None,
        drafter=SimpleNamespace(propose=Mock()),
    )
    QaicModelRunnerAoT.sample_tokens(runner, None)
    model.queue_dflash_prefix.assert_called_once_with(sampled[:executed])
    for row, slot in enumerate(slots):
        count = len(sampled[row])
        np.testing.assert_array_equal(model._dflash_prefix_ids[slot], ids[row, 16:])
        np.testing.assert_array_equal(
            model._dflash_prefix_positions[:, slot, :count],
            positions[:, row, 16 : 16 + count],
        )
        assert np.all(model._dflash_prefix_positions[:, slot, count:] == -1)
    assert model._dflash_decode_slots is None
    assert runner.execute_model_state is None


@pytest.fixture
def proposer():
    p = QaicDFlashProposer.__new__(QaicDFlashProposer)
    p.block_size = p.target_seq_len = 4
    p.max_model_len = 128
    p._req_state = {}
    p._context_sliding_layers = set()
    p._mask_row = np.full(4, 9, dtype=np.int64)
    p._dlm_input_ids = np.zeros((4, 4), dtype=np.int64)
    p._dlm_position_ids = np.zeros((4, 4), dtype=np.int64)
    p._dlm_position_ids_target = np.zeros((4, 4), dtype=np.int64)
    p._dlm_target_hidden = np.zeros((4, 4, 8), dtype=np.float32)
    p._dlm_batch_index = np.zeros((4, 1), dtype=np.int64)
    p._dlm_logits_buf = np.zeros((4, 4, 16), dtype=np.float32)
    shape = (4, 2, 128, 8)
    p.model = SimpleNamespace(
        kv_cache_info=[(shape, np.float32, 32768, None)] * 4,
        session=SimpleNamespace(np_run=Mock(return_value=3), complete_inf=Mock()),
    )
    return p


@pytest.mark.parametrize("length", [1, 7, 8, 9, 31, 124])
@pytest.mark.parametrize("slot", [0, 3])
def test_import_runs_one_block_without_prompt_projection(proposer, length, slot):
    buffers = [np.zeros((1, 2, length, 8), dtype=np.float32) for _ in range(4)]
    logits = np.zeros((1, 1, 16), dtype=np.float32)
    logits[..., 7] = 1
    proposer._dlm_logits_buf[0, :, 5] = 1
    proposer.prefill_from_context_kv("r", slot, buffers, length, logits)
    call = proposer.model.session.np_run.call_args
    proposer.model.session.np_run.assert_called_once()
    assert all(
        a is b for a, b in zip(call.kwargs["kv_handoff"][0], buffers, strict=True)
    )
    assert call.kwargs["kv_handoff"][1] == slot
    inputs = call.args[0]
    assert np.all(inputs["position_ids_target"] == -1)
    np.testing.assert_array_equal(
        inputs["position_ids"][0], np.arange(length, length + 4)
    )
    assert np.all(inputs["position_ids"][1:] == -1)
    np.testing.assert_array_equal(inputs["batch_index"][:, 0], [slot, -1, -1, -1])
    np.testing.assert_array_equal(inputs["input_ids"][0], [7, 9, 9, 9])
    proposer.model.session.complete_inf.assert_called_once_with(3, is_prefill=True)
    state = proposer._req_state["r"]
    assert state.position_counter == length - 1
    assert state.candidates_from_prefill
    np.testing.assert_array_equal(state.dlm_candidates, [5] * 4)


def test_context_limit_falls_back_to_target_only(proposer):
    buffers = [np.zeros((1, 2, 125, 8), dtype=np.float32) for _ in range(4)]
    proposer.prefill_from_context_kv("r", 0, buffers, 125, np.zeros((1, 1, 16)))
    proposer.model.session.np_run.assert_not_called()
    assert proposer._req_state["r"].dlm_candidates is None


def test_native_draft_heads_expand_without_changing_token_order(proposer):
    source = np.arange(56, dtype=np.float32).reshape(1, 1, 7, 8)
    buffers = [source.copy() for _ in range(4)]
    proposer.prefill_from_context_kv("r", 0, buffers, 7, np.zeros((1, 1, 16)))
    imported, _ = proposer.model.session.np_run.call_args.kwargs["kv_handoff"]
    for received in imported:
        np.testing.assert_array_equal(received[:, 0:1], source)
        np.testing.assert_array_equal(received[:, 1:2], source)
    assert all(buffer.shape == source.shape for buffer in buffers)


@pytest.mark.parametrize("length", [7, 8, 9, 15, 16, 17, 33])
@pytest.mark.parametrize("heads", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
def test_sliding_import_preserves_absolute_positions(proposer, length, heads, dtype):
    proposer._context_sliding_layers = {0}
    full = ((4, 2, 128, 8), dtype, 32768, None)
    sliding = ((4, 2, 8, 8), dtype, 2048, None)
    proposer.model.kv_cache_info = [sliding, sliding, full, full]
    source = np.arange(heads * length * 8).astype(dtype).reshape(1, heads, length, 8)
    buffers = [source.copy() for _ in range(4)]
    proposer.prefill_from_context_kv("r", 3, buffers, length, np.zeros((1, 1, 16)))
    imported, slot = proposer.model.session.np_run.call_args.kwargs["kv_handoff"]
    assert slot == 3
    expanded = np.repeat(source, 2 // heads, axis=1)
    for index, received in enumerate(imported):
        capacity = 8 if index < 2 else 128
        assert received.shape[2] == min(capacity, length)
        for position in range(max(0, length - capacity), length):
            np.testing.assert_array_equal(
                received[:, :, position % capacity], expanded[:, :, position]
            )
    for buffer in buffers:
        np.testing.assert_array_equal(buffer, source)


def test_full_attention_import_rejects_short_cache(proposer):
    proposer.model.kv_cache_info = [((4, 2, 8, 8), np.float32, 2048, None)] * 4
    with pytest.raises(ValueError, match="full-attention cache"):
        proposer.prefill_from_context_kv(
            "r",
            0,
            [np.zeros((1, 2, 9, 8), dtype=np.float32)] * 4,
            9,
            np.zeros((1, 1, 16)),
        )
    proposer.model.session.np_run.assert_not_called()


@pytest.mark.parametrize("length", [1, 33, 79])
@pytest.mark.parametrize("slot", [0, 3])
def test_hybrid_handoff_updates_only_last_prompt_token(proposer, length, slot):
    buffers = [np.zeros((1, 2, length, 8), dtype=np.float32) for _ in range(4)]
    hidden = np.arange(8, dtype=np.float32).reshape(1, 1, 8)
    proposer.prefill_from_context_kv(
        "r", slot, buffers, length, np.zeros((1, 1, 16)), target_hidden=hidden
    )
    inputs = proposer.model.session.np_run.call_args.args[0]
    assert inputs["position_ids_target"][0, 0] == length - 1
    assert np.count_nonzero(inputs["position_ids_target"] >= 0) == 1
    np.testing.assert_array_equal(inputs["target_hidden"][0, 0], hidden[0, 0])
    assert np.count_nonzero(inputs["target_hidden"][1:]) == 0
    assert proposer.model.session.np_run.call_count == 1


@pytest.mark.parametrize("bad", ["count", "length", "heads", "dtype"])
def test_invalid_cache_handoff_fails_before_device_run(proposer, bad):
    buffers = [np.zeros((1, 2, 7, 8), dtype=np.float32) for _ in range(4)]
    if bad == "count":
        buffers.pop()
    elif bad == "length":
        buffers[0] = buffers[0][:, :, :3]
    elif bad == "heads":
        buffers[0] = np.zeros((1, 3, 7, 8), dtype=np.float32)
    else:
        buffers[0] = buffers[0].astype(np.float16)
    with pytest.raises(ValueError, match="DFlash"):
        proposer.prefill_from_context_kv("r", 0, buffers, 7, np.zeros((1, 1, 16)))
    proposer.model.session.np_run.assert_not_called()


@pytest.mark.parametrize("is_prefill", [True, False])
@pytest.mark.parametrize("handoff", [True, False])
def test_session_import_binds_the_execution_object_before_enqueue(is_prefill, handoff):
    session = qaic_session_np.QAICInferenceSession.__new__(
        qaic_session_np.QAICInferenceSession
    )
    session.prefill_available_exec_objs = Queue()
    session.prefill_available_exec_objs.put(2)
    session.async_scheduling_exec_timeout = 1
    session.decode_execObj_idx = 0
    session.decode_buff_map = [("past_key.0", 7), ("past_value.0", 8)]
    success = qaic_session_np.qaicrt.QStatus.QS_SUCCESS
    session.execObj = [Mock(), Mock(), Mock()]
    selected = 2 if is_prefill else 0
    session.execObj[selected].setData.return_value = success
    session.queue = SimpleNamespace(enqueue=Mock(return_value=success))
    session.get_tuple_list_from_dict = Mock(return_value=[])
    session.set_data_for_kv_handoff = Mock()
    events = Mock()
    events.attach_mock(session.set_data_for_kv_handoff, "import_kv")
    events.attach_mock(session.execObj[selected].setData, "set_inputs")
    events.attach_mock(session.queue.enqueue, "enqueue")
    caches = [np.zeros((1, 2, 7, 8), dtype=np.float32) for _ in range(2)]
    kwargs = {"kv_handoff": (caches, 3)} if handoff else {}
    assert session.np_run({}, is_prefill=is_prefill, **kwargs) == selected
    if handoff:
        session.set_data_for_kv_handoff.assert_called_once_with(
            caches,
            [("batch_index", 3), ("ctx_start", 0)],
            session.decode_buff_map,
            selected,
        )
    else:
        session.set_data_for_kv_handoff.assert_not_called()
    expected_order = (
        ["import_kv", "set_inputs", "enqueue"] if handoff else ["set_inputs", "enqueue"]
    )
    assert [call[0] for call in events.mock_calls] == expected_order
    session.queue.enqueue.assert_called_once_with(session.execObj[selected])


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("target_width", [None, 4])
def test_draft_transfer_bindings_are_enabled_only_for_context_kv(
    proposer, monkeypatch, enabled, target_width
):
    from vllm_qaic.spec_decode import dflash_draft_model

    original = {"prefill_seq_len": 4}
    if target_width is not None:
        original["qaic_config"] = {"dflash_target_seq_len": target_width}
    proposer._draft_vllm_config = SimpleNamespace(
        additional_config={"override_qaic_config": original},
        model_config=SimpleNamespace(model="draft"),
    )
    proposer.context_kv = enabled
    proposer.tlm_prefill_seq_len = 8
    proposer.decode_bsz = 4
    proposer.mask_token_id = 9
    loader = Mock(side_effect=RuntimeError("captured compile options"))
    monkeypatch.setattr(dflash_draft_model, "load_qaic_model", loader)
    with pytest.raises(RuntimeError, match="captured compile options"):
        proposer.load_model()
    options = _clean_config(
        loader.call_args.args[0].additional_config["override_qaic_config"]
    )
    assert (
        options.get("kv_cache_prefix") == qaic_session_np.VLLM_KV_CACHE_PREFIX.lower()
    ) == enabled
    assert options.get("split_model_io", False) == enabled
    expected = {"prefill_seq_len": 4}
    if target_width is not None:
        expected["qaic_config"] = {"dflash_target_seq_len": target_width}
    assert original == expected
    assert options["qaic_config"].get("dflash_target_seq_len", proposer.block_size) == (
        4 if enabled or target_width is not None else 8
    )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("role", [None, "kv_producer", "kv_consumer"])
@pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
@pytest.mark.parametrize("dflash2", [False, True])
def test_context_compile_only_injects_prompt_kv_for_disagg_producer(
    monkeypatch, enabled, role, model_type, dflash2
):
    from vllm_qaic.model_loader import qaic

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            quantization=None,
            max_model_len=4096,
            runner_type="generate",
            is_multimodal_model=True,
            hf_config=SimpleNamespace(
                model_type=model_type, vision_config=SimpleNamespace(image_size=448)
            ),
            multimodal_config=SimpleNamespace(mm_processor_kwargs={}),
        ),
        cache_config=SimpleNamespace(
            cache_dtype="auto", num_cpu_blocks=4, enable_prefix_caching=False
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        lora_config=None,
        kv_transfer_config=None if role is None else SimpleNamespace(kv_role=role),
        speculative_config=SimpleNamespace(method="dflash", num_speculative_tokens=15),
        additional_config={
            "device_group": [0, 1, 2, 3],
            "override_qaic_config": {
                "num_cores": 8,
                "height": 448,
                "width": 448,
                "qaic_config": {"dflash_context_kv": enabled},
            },
            "dflash_cfg": {
                "block_size": 16,
                "target_layer_ids": [1, 3],
                "dlm_repo": "draft",
                "tlm_repo": "target",
                "tlm_model_type": model_type,
                "is_dflash2": dflash2,
            },
        },
    )
    monkeypatch.setattr(
        qaic, "QAIC_DEVICE_CONFIG", {"default": {}, "target": {}, "draft": {}}
    )
    if enabled and role is None:
        with pytest.raises(ValueError, match="only supported in disaggregated"):
            qaic._get_qaic_compile_config(config, "target")
        return
    result = qaic._get_qaic_compile_config(config, "target")
    assert result.qaic_config.get("dflash_context_kv", False) == (
        enabled and role == "kv_producer"
    )
    assert result.cfg["prefill_only"] is True
    assert result.qaic_config.get("dflash2_checkpoint") == (
        "draft" if dflash2 else None
    )
    if role is None:
        assert "kv_cache_prefix" not in result.cfg
    else:
        assert result.cfg["kv_cache_prefix"] == qaic_session_np.VLLM_KV_CACHE_PREFIX


@pytest.mark.parametrize("context_import", [True, False])
def test_draft_compile_preserves_case_sensitive_transfer_prefix(
    monkeypatch, context_import
):
    from vllm_qaic.model_loader import qaic

    override = {"num_cores": 8}
    if context_import:
        override.update(
            kv_cache_prefix=qaic_session_np.VLLM_KV_CACHE_PREFIX, split_model_io=True
        )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            quantization=None,
            max_model_len=4096,
            runner_type="generate",
            is_multimodal_model=False,
            hf_config=SimpleNamespace(model_type="qwen3"),
        ),
        cache_config=SimpleNamespace(
            cache_dtype="auto", num_cpu_blocks=4, enable_prefix_caching=False
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        lora_config=None,
        kv_transfer_config=None,
        speculative_config=None,
        additional_config={
            "device_group": [0, 1, 2, 3],
            "override_qaic_config": override,
            "dflash_cfg": {
                "block_size": 16,
                "target_layer_ids": [1, 3],
                "dlm_repo": "draft",
                "tlm_repo": "target",
                "tlm_model_type": "qwen3_5",
            },
        },
    )
    monkeypatch.setattr(
        qaic, "QAIC_DEVICE_CONFIG", {"default": {}, "target": {}, "draft": {}}
    )
    result = qaic._get_qaic_compile_config(config, "draft")
    assert result.cfg.get("kv_cache_prefix") == (
        qaic_session_np.VLLM_KV_CACHE_PREFIX if context_import else None
    )
    assert result.cfg.get("split_model_io", False) == context_import
    assert not result.qaic_config.get("dflash_context_kv")


@pytest.mark.parametrize("producer", [True, False])
@pytest.mark.parametrize("count", [0, 4, 8, 10])
def test_context_qpc_rejects_incompatible_cache_counts(producer, count):
    model = SimpleNamespace(
        dflash_context_kv=True,
        disagg_producer_en=producer,
        _context_target_cache_count=4,
        _context_draft_cache_count=4,
        kv_cache_info=[None] * count,
    )
    if count == (8 if producer else 4):
        QaicCausalLM._validate_context_kv_bindings(model)
    else:
        with pytest.raises(ValueError, match="cache bindings"):
            QaicCausalLM._validate_context_kv_bindings(model)
    model.dflash_context_kv = False
    QaicCausalLM._validate_context_kv_bindings(model)


def test_native_metadata_uses_draft_heads_for_appended_caches():
    target = [
        ((1, 8, 4), np.dtype("float32"), 128, KVCacheKind.LA_CONV),
        ((1, 8, 4, 4), np.dtype("float32"), 512, KVCacheKind.LA_RECURRENT),
        ((1, 4, 128, 8), np.dtype("uint8"), 4096, KVCacheKind.FA),
        ((1, 4, 128, 8), np.dtype("uint8"), 4096, KVCacheKind.FA),
    ]
    draft = [((1, 8, 128, 8), np.dtype("uint8"), 8192, KVCacheKind.FA)] * 4
    model = SimpleNamespace(
        dflash_context_kv=True,
        _context_target_cache_count=4,
        _context_draft_heads=2,
        native_kv_heads=4,
        ctx_len=128,
        kv_cache_info=target + draft,
    )
    result = QaicCausalLM.native_kv_cache_info.fget(model)
    assert result[:4] == target
    assert all(info[0] == (1, 2, 128, 8) for info in result[4:])
    assert model.kv_cache_info == target + draft


def test_consumer_target_does_not_import_or_remove_draft_buffers():
    target = np.ones((1, 2, 7, 8), dtype=np.float32)
    draft = np.full((1, 2, 7, 8), 2, dtype=np.float32)
    buffers = [[target, draft, draft]]
    handoff = Mock()
    model = SimpleNamespace(
        dflash_disagg=True,
        dflash_context_kv=True,
        decode_execObj_idx=0,
        include_sampler=False,
        kv_cache_info=[((1, 2, 128, 8), np.dtype("float32"), 8192, KVCacheKind.FA)],
        session=SimpleNamespace(
            _is_minimax_m3=False,
            decode_buff_map=[("past_key.0", 1)],
            set_data_for_kv_handoff=handoff,
        ),
    )
    QaicCausalLM._kv_handoff(model, [0], buffers)
    assert len(handoff.call_args.args[0]) == 1
    assert handoff.call_args.args[0][0] is target
    assert len(buffers[0]) == 3 and buffers[0][1] is draft


@pytest.mark.parametrize("consumer", [True, False])
def test_context_metadata_uses_device_caches_without_prompt_feature_buffer(
    monkeypatch, consumer
):
    from vllm_qaic.model_loader import qaic
    from vllm_qaic.worker import model_runner

    target = [((1, 4, 128, 8), np.dtype("uint8"), 4096, KVCacheKind.FA)] * 4
    draft = [((1, 8, 128, 8), np.dtype("uint8"), 8192, KVCacheKind.FA)] * 2
    native_draft = [((1, 2, 128, 8), np.dtype("uint8"), 8192, KVCacheKind.FA)] * 2
    model = SimpleNamespace(
        disagg_serving_en=True,
        dflash_disagg=True,
        dflash_context_kv=True,
        kv_cache_info=target if consumer else target + draft,
        native_kv_cache_info=target if consumer else target + native_draft,
        decode_ks=[15],
        prefill_seq_len=128,
    )
    drafter = (
        SimpleNamespace(
            load_model=Mock(),
            model=SimpleNamespace(
                kv_cache_info=draft,
                native_kv_cache_info=native_draft,
            ),
        )
        if consumer
        else None
    )
    runner = SimpleNamespace(
        is_kv_consumer=consumer,
        model_config=SimpleNamespace(model="target"),
        num_spec_tokens=15,
        speculative_config=SimpleNamespace(
            use_dflash=lambda: True, uses_draft_model=lambda: False
        ),
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector="QaicConnector")
        ),
        drafter=drafter,
        lora_config=None,
        _setup_dflash_hidden_capture=Mock(),
    )
    monkeypatch.setattr(qaic, "load_qaic_model", Mock(return_value=model))
    monkeypatch.setattr(
        model_runner, "set_current_vllm_config", lambda _: nullcontext()
    )
    model_runner.QaicModelRunnerAoT.load_model(runner)
    assert runner.kv_cache_info == target + draft
    assert runner.native_kv_cache_info == target + native_draft
    assert runner._setup_dflash_hidden_capture.call_count == int(consumer)
    if consumer:
        assert drafter.context_kv
        assert drafter.tlm_prefill_seq_len == 128
