# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Ground truth for GLM-5.3 (glm_moe_dsa / GlmMoeDsaForCausalLM) decode-BS16
KV handoff shapes.

Dimensions below (CL=2048, KV_LORA_RANK=512, QK_ROPE_HEAD_DIM=64,
INDEXER_HEAD_DIM=128) come from the real zai-org/GLM-5.3 `config.json`
(kv_lora_rank, qk_rope_head_dim, index_head_dim) plus the real TS16/BS16
decode binding table for `indexer_key`/`compressed_kv`/`k_pe`, not from
`KVCacheInfo`/`qaic_utils.py` -- the point is to give the tests in
`test_glm_kv_cache_transforms.py` something to check the real transform
code against that was not derived from that same code.

`indexer_key` is architecturally identical to MiniMax M3's T1 INDEX
reshape: one native (BATCH=1, HEADS=1, CL, INDEXER_HEAD_DIM) buffer is
split across TS16 CP lanes into the HEADS axis, giving a decode shape of
(BS, TS, CL/TS, INDEXER_HEAD_DIM). `compressed_kv`/`k_pe` are MLA-style
per-request state folded into a DP16 axis (T3), the same ABI as
DeepSeek V4's CSA1/CSA3/CSA4/HCA2/HCA3 kinds.
"""

from dataclasses import dataclass

from vllm_qaic.utils.qaic_utils import KVCacheKind, KVCacheTransformation

MODEL_TYPE = "glm_moe_dsa"
ARCHITECTURES = ("GlmMoeDsaForCausalLM",)

BS = 16
TS = 16
CL = 2048
INDEXER_HEAD_DIM = 128
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64


@dataclass(frozen=True)
class KindFixture:
    kv_kind: KVCacheKind
    name_suffix: str
    transformation: KVCacheTransformation
    native_shape: tuple
    decode_shape: tuple


GLM_DECODE_BS16_SHAPES: list[KindFixture] = [
    KindFixture(
        KVCacheKind.INDEX,
        "indexer_key",
        KVCacheTransformation.T1,
        (1, 1, CL, INDEXER_HEAD_DIM),
        (BS, TS, CL // TS, INDEXER_HEAD_DIM),
    ),
    KindFixture(
        KVCacheKind.GLM_CKV,
        "compressed_kv",
        KVCacheTransformation.T3,
        (1, CL, KV_LORA_RANK),
        (1, BS, CL, KV_LORA_RANK),
    ),
    KindFixture(
        KVCacheKind.GLM_KPE,
        "k_pe",
        KVCacheTransformation.T3,
        (1, CL, QK_ROPE_HEAD_DIM),
        (1, BS, CL, QK_ROPE_HEAD_DIM),
    ),
]
