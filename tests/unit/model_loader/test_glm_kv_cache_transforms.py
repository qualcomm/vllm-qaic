# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Verify KV handoff for GLM-5.3 (glm_moe_dsa): do `indexer_key` (T1,
MiniMax-M3-style CP16 reshape), `compressed_kv`, and `k_pe` (both T3,
DeepSeek-style DP16-fold) in `qaic_utils.KVCacheInfo` actually produce the
shapes the real compiled decode QPC expects, and do the DimSpecs built for
a transformed buffer write only the one row that request owns?

Ground-truth native/decode shapes come from `glm_kv_transform_reference.py`,
which was built from the real zai-org/GLM-5.3 `config.json` plus the real
TS16/BS16 decode binding table, not from this code.
"""

import json
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from tests.unit.model_loader.glm_kv_transform_reference import (
    ARCHITECTURES,
    GLM_DECODE_BS16_SHAPES,
    MODEL_TYPE,
)
from vllm_qaic.model_loader.qaic_session_np import (
    QAICInferenceSession,
    aic_to_np_dtype_mapping,
)
from vllm_qaic.utils.qaic_utils import (
    KVCacheInfo,
    KVCacheKind,
    KVCacheModelFamily,
    KVCacheTransformation,
    KVGranularity,
)


@pytest.mark.parametrize(
    "model_type,architectures",
    [
        ("glm4", ("Glm4ForCausalLM",)),
        ("chatglm", ("ChatGLMModel",)),
    ],
)
def test_plain_glm_models_are_not_misclassified_as_glm_moe_dsa(model_type, architectures):
    """Standard GLM-4/ChatGLM configs use ordinary attention, not the
    MLA/indexer KV layout this family's transforms assume. A bare "glm"
    substring match would wrongly rope them in; the real match target is
    the specific `glm_moe_dsa` model_type / `GlmMoeDsaForCausalLM`
    architecture from the actual GLM-5.3 config.json.
    """
    assert (
        KVCacheInfo.model_family(model_type, architectures)
        != KVCacheModelFamily.GLM
    )

# Real binding names use the substrings `KVCacheInfo._glm_kind` matches on,
# with a layer index in the `layers.<N>.<suffix>` convention `classify()`'s
# layer-parsing requires (NOT a leading `model.` prefix).
NAME_FOR_KIND = {
    KVCacheKind.INDEX: "layers.3.indexer_key_retainedstate",
    KVCacheKind.GLM_CKV: "layers.3.compressed_kv_retainedstate",
    KVCacheKind.GLM_KPE: "layers.3.k_pe_retainedstate",
}

# Any key already present in the real dtype table; its concrete dtype
# doesn't matter for these tests, only that it's a valid binding.type.
_STUB_ELEM_TYPE = next(iter(aic_to_np_dtype_mapping))


def _build_info(fixture, index_block_size=1):
    return KVCacheInfo.from_binding(
        NAME_FOR_KIND[fixture.kv_kind],
        model_type=MODEL_TYPE,
        architectures=ARCHITECTURES,
        layer_types=None,
        native_kv_heads=1,
        index_block_size=index_block_size,
        csa_indexer_cp=16,
        hca_compressed_kv_cp=16,
    )


@pytest.mark.parametrize(
    "fixture", GLM_DECODE_BS16_SHAPES, ids=[f.kv_kind.value for f in GLM_DECODE_BS16_SHAPES]
)
def test_binding_name_classifies_to_the_right_kind_and_transform(fixture):
    name = NAME_FOR_KIND[fixture.kv_kind]
    info = _build_info(fixture)
    assert info.kv_kind == fixture.kv_kind, (
        f"binding name {name!r} classified as {info.kv_kind}, expected "
        f"{fixture.kv_kind} -- NAME_FOR_KIND is out of sync with "
        f"KVCacheInfo._glm_kind"
    )
    assert info.transformation == fixture.transformation, (
        f"{fixture.kv_kind.value}: got transformation {info.transformation}, "
        f"expected {fixture.transformation} from KVCacheInfo.from_binding's "
        f"GLM transformation map"
    )


@pytest.mark.parametrize(
    "fixture", GLM_DECODE_BS16_SHAPES, ids=[f.kv_kind.value for f in GLM_DECODE_BS16_SHAPES]
)
def test_apply_produces_exactly_one_requests_contribution(fixture):
    """A correct per-request handoff writes this request's full content
    into exactly the slice of the decode binding it owns, and nothing more:
    for T1 (`indexer_key`), that's the whole CP16-split buffer at one
    BS-batch row (axis 0 sliced to 1, CP/heads axis 0 kept at full TS16);
    for T3 (`compressed_kv`/`k_pe`), that's one DP16 lane (axis 1 sliced to
    1, axis 0 -- a true constant for these kinds -- kept at its decode size).
    """
    info = _build_info(fixture)
    native = np.arange(np.prod(fixture.native_shape), dtype=np.float32).reshape(
        fixture.native_shape
    )
    result = info.apply(native, fixture.decode_shape)

    batch_axis = info.batch_axis(fixture.decode_shape)
    expected_shape = tuple(
        1 if axis == batch_axis else size
        for axis, size in enumerate(fixture.decode_shape)
    )
    assert result.shape == expected_shape, (
        f"{fixture.kv_kind.value}: apply({fixture.native_shape}) -> "
        f"{result.shape}, expected one request's row {expected_shape} of "
        f"the real decode shape {fixture.decode_shape}"
    )


@pytest.mark.parametrize(
    "fixture",
    [f for f in GLM_DECODE_BS16_SHAPES if f.kv_kind != KVCacheKind.INDEX],
    ids=lambda f: f.kv_kind.value,
)
def test_native_shape_is_the_true_inverse_of_apply_for_t3_kinds(fixture):
    """`compressed_kv`/`k_pe` share DeepSeek's T3 ABI, where native_shape()
    is a straightforward (batch, slots, features) readback of the decode
    binding shape -- verify it actually agrees with what apply() does.
    """
    info = _build_info(fixture)
    predicted_native = info.native_shape(fixture.decode_shape)
    assert predicted_native == fixture.native_shape, (
        f"{fixture.kv_kind.value}: native_shape({fixture.decode_shape}) = "
        f"{predicted_native}, but the real native shape is {fixture.native_shape}"
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known pre-existing bug in KVCacheInfo.native_shape()'s T1 branch: "
        "it reads `batch = decode_shape[0]` directly from the full decode "
        "binding shape (16 for BS16), but apply() actually produces/expects "
        "a single-request native batch of 1. Confirmed live in production "
        "via QaicCausalLM.native_kv_cache_info (qaic.py), which feeds the "
        "full compiled binding shape into native_shape(). Also affects "
        "MiniMax M3's FA/MSA/INDEX kinds (same T1 branch). Filed separately "
        "per explicit decision not to fix it in the GLM-support PR."
    ),
)
def test_native_shape_t1_index_matches_the_true_native_batch():
    fixture = next(f for f in GLM_DECODE_BS16_SHAPES if f.kv_kind == KVCacheKind.INDEX)
    info = _build_info(fixture)
    predicted_native = info.native_shape(fixture.decode_shape)
    assert predicted_native == fixture.native_shape, (
        f"native_shape({fixture.decode_shape}) = {predicted_native}, "
        f"but the real native shape is {fixture.native_shape}"
    )


def test_indexer_key_apply_requires_index_block_size():
    """GLM-5.3's HF config has no `sparse_attention_config.sparse_block_size`
    (unlike DeepSeek), so `qaic.py` must not leave index_block_size at its
    None default for GLM -- it defaults to 1 instead (indexer_key's CP16
    reshape is already slot-aligned at block_size=1, per the shapes in
    `glm_kv_transform_reference.py`). Verify both halves of that contract:
    None still fails loudly, and 1 actually works.
    """
    fixture = next(f for f in GLM_DECODE_BS16_SHAPES if f.kv_kind == KVCacheKind.INDEX)
    native = np.zeros(fixture.native_shape, dtype=np.float32)

    info_without_block_size = _build_info(fixture, index_block_size=None)
    with pytest.raises(ValueError, match="index_block_size is required"):
        info_without_block_size.apply(native, fixture.decode_shape)

    info_with_block_size = _build_info(fixture, index_block_size=1)
    result = info_with_block_size.apply(native, fixture.decode_shape)
    assert result.shape == (1, fixture.decode_shape[1], *fixture.decode_shape[2:])


def _make_stub_session(name: str, decode_binding_dims: tuple):
    binding = SimpleNamespace(
        name=name, type=_STUB_ELEM_TYPE, index=0, dims=list(decode_binding_dims)
    )
    session = SimpleNamespace(
        bindings=[binding],
        binding_index_map={name: 0},
        model_type=MODEL_TYPE,
        model_arch_hf=ARCHITECTURES,
        model_layer_types=(),
        native_kv_heads=1,
        index_block_size=1,
        sliding_window=None,
        csa_indexer_cp=16,
        hca_compressed_kv_cp=16,
    )
    session._kv_binding_info = MethodType(QAICInferenceSession._kv_binding_info, session)
    session.build_slicing_spec_handle_from_buffers = MethodType(
        QAICInferenceSession.build_slicing_spec_handle_from_buffers, session
    )
    return session


@pytest.mark.parametrize(
    "fixture", GLM_DECODE_BS16_SHAPES, ids=[f.kv_kind.value for f in GLM_DECODE_BS16_SHAPES]
)
def test_handoff_dim_specs_scope_to_the_single_row_this_request_owns(fixture, monkeypatch):
    """The crux of the KV-handoff verify mechanism: the DimSpecs written for
    *this* request's handoff must scope its batch_axis to size 1 at this
    request's own 'batch_index' placeholder, and leave every other axis as a
    plain full-size write -- except the PARTIAL-granularity context axis
    (indexer_key only), which is scoped by 'ctx_start' instead. Anything
    looser would stomp on every other live request's KV state in the same
    call.
    """
    name = NAME_FOR_KIND[fixture.kv_kind]
    session = _make_stub_session(name, fixture.decode_shape)
    info = session._kv_binding_info(name)
    assert info.kv_kind == fixture.kv_kind

    native = np.zeros(fixture.native_shape, dtype=np.float32)
    transformed = info.apply(native, fixture.decode_shape)

    captured = {}

    def fake_get_slicing_spec_handle(buffer_spec_json):
        captured["json"] = json.loads(buffer_spec_json)
        return "stub-handle"

    monkeypatch.setattr(
        session, "get_slicing_spec_handle", fake_get_slicing_spec_handle, raising=False
    )
    session.build_slicing_spec_handle_from_buffers({name: transformed})

    dim_specs = captured["json"]["BufferSpecs"][0]["DimSpecs"]
    shape = transformed.shape

    if fixture.kv_kind == KVCacheKind.INDEX:
        assert info.granularity == KVGranularity.PARTIAL
        assert dim_specs[0] == {"start": "batch_index", "size": 1}, dim_specs
        assert dim_specs[1] == {"start": 0, "size": shape[1]}, dim_specs
        assert dim_specs[2]["start"] == "ctx_start", dim_specs
        assert dim_specs[2]["size"] == shape[2], dim_specs
        assert dim_specs[3] == {"start": 0, "size": shape[3]}, dim_specs
    else:
        assert info.granularity == KVGranularity.FULL
        assert dim_specs[0] == {"start": 0, "size": 1}, dim_specs
        assert dim_specs[1] == {"start": "batch_index", "size": 1}, dim_specs
        assert dim_specs[2] == {"start": 0, "size": shape[2]}, dim_specs
        assert dim_specs[3] == {"start": 0, "size": shape[3]}, dim_specs
