# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Host checks for position_ids rank mismatches against the QPC binding."""

import numpy as np
import pytest

from vllm_qaic.model_loader.qaic_session_np import QAICInferenceSession, aicapi


def _session(position_dims):
    session = object.__new__(QAICInferenceSession)
    session.bindings = [
        aicapi.IoBinding(name="input_ids", dims=position_dims[-2:]),
        aicapi.IoBinding(name="position_ids", dims=position_dims),
    ]
    session.binding_index_map = {"input_ids": 0, "position_ids": 1}
    return session


def _prepare(session, positions):
    inputs = {
        "input_ids": np.zeros(positions.shape[-2:], dtype=np.int64),
        "position_ids": positions,
    }
    session._make_inputs_contiguous(inputs)
    submitted = inputs["position_ids"]
    assert submitted.flags.c_contiguous
    assert submitted.dtype == np.int64
    return submitted


@pytest.mark.parametrize("seq_len", [64, 1])
def test_text_positions_match_text_binding(seq_len):
    positions = np.arange(2 * seq_len, dtype=np.int64).reshape(2, seq_len)
    submitted = _prepare(_session([2, seq_len]), positions)
    np.testing.assert_array_equal(submitted, positions)


@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("seq_len", [64, 1])
def test_text_positions_on_mrope_binding_fail_loudly(channels, seq_len):
    positions = np.zeros((2, seq_len), dtype=np.int64)
    with pytest.raises(ValueError, match="position_ids has shape"):
        _prepare(_session([channels, 2, seq_len]), positions)


def test_mrope_positions_pass_through_unchanged():
    positions = np.arange(4 * 16, dtype=np.int64).reshape(4, 1, 16)[:, :, ::2]
    assert not positions.flags.c_contiguous
    submitted = _prepare(_session([4, 1, 8]), positions)
    np.testing.assert_array_equal(submitted, positions)


def test_mrope_positions_on_text_binding_fail_loudly():
    positions = np.zeros((4, 1, 8), dtype=np.int64)
    with pytest.raises(ValueError, match="position_ids has shape"):
        _prepare(_session([1, 8]), positions)


def test_channel_count_mismatch_fails_loudly():
    positions = np.zeros((3, 1, 8), dtype=np.int64)
    with pytest.raises(ValueError, match="position_ids has shape"):
        _prepare(_session([4, 1, 8]), positions)


def test_flat_positions_on_mrope_binding_fail_loudly():
    positions = np.zeros(8, dtype=np.int64)
    with pytest.raises(ValueError, match="re-export and recompile"):
        _prepare(_session([4, 1, 8]), positions)
