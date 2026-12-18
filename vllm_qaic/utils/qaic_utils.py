# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

"""Shared QAIC utilities used across vLLM"""

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import regex as re

from vllm_qaic.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig

logger = init_logger(__name__)


# Target architectures supported by the QAIC DFlash integration.
# Gemma4 dense/MoE share "gemma4"; Qwen3.6 MoE uses "qwen3_5_moe".
DFLASH_VLM_MODEL_TYPES = frozenset({"gemma4", "qwen3_vl", "qwen3_5", "qwen3_5_moe"})
DFLASH_MODEL_TYPES = DFLASH_VLM_MODEL_TYPES | frozenset({"qwen3", "llama", "gpt_oss"})
# Qwen3.5 GDN hybrids: verify replays the previous block, so verify graph is 2B wide.
DFLASH_HYBRID_MODEL_TYPES = DFLASH_VLM_MODEL_TYPES & {"qwen3_5", "qwen3_5_moe"}


class KVGranularity(Enum):
    """Whether handoff transfers a context prefix or the complete state."""

    PARTIAL = "PARTIAL"
    FULL = "FULL"


class KVCacheTransformation(Enum):
    """Layout operation applied to a per-request KV handoff buffer."""

    T0 = "T0"
    T1 = "T1"
    T2 = "T2"
    T3 = "T3"
    T4 = "T4"


class KVCacheModelFamily(Enum):
    """Supported model families with nonstandard KV layouts."""

    GENERIC = "generic"
    MINIMAX_M3 = "minimax_m3"
    DEEPSEEK_V4 = "deepseek_v4"
    GLM = "glm"


class KVCacheKind(Enum):
    """Simple enum class to store different type of kv$ supported on qaic"""

    FA = "FA"
    LA_CONV = "LA_CONV"
    LA_RECURRENT = "LA_RECURRENT"
    MSA = "MSA"
    INDEX = "INDEX"
    CSA0 = "CSA0"
    CSA1 = "CSA1"
    CSA2 = "CSA2"
    CSA3 = "CSA3"
    CSA4 = "CSA4"
    HCA0 = "HCA0"
    HCA1 = "HCA1"
    HCA2 = "HCA2"
    HCA3 = "HCA3"
    SWA = "SWA"
    GLM_CKV = "GLM_CKV"
    GLM_KPE = "GLM_KPE"

    @property
    def granularity(self) -> KVGranularity:
        if self in (
            KVCacheKind.FA,
            KVCacheKind.MSA,
            KVCacheKind.INDEX,
            KVCacheKind.CSA1,
            KVCacheKind.CSA2,
        ):
            return KVGranularity.PARTIAL
        return KVGranularity.FULL

    @property
    def compression_ratio(self) -> int:
        """Tokens per compressed slot; only PARTIAL kinds use it for slicing."""
        if self in (KVCacheKind.CSA1, KVCacheKind.CSA2):
            return 4
        if self == KVCacheKind.HCA1:
            # HCA1 compresses at 128 tokens, but remains a full-state handoff.
            return 128
        return 1


@dataclass(frozen=True)
class KVCacheInfo:
    """Model-aware metadata and transform policy for one KV binding."""

    TS: ClassVar[int] = 16

    kv_kind: KVCacheKind
    granularity: KVGranularity
    transformation: KVCacheTransformation = KVCacheTransformation.T0
    model_type: str | None = None
    model_architectures: tuple[str, ...] = ()
    model_layer_types: tuple[str, ...] = ()
    native_kv_heads: int = 1
    index_block_size: int | None = None
    sliding_window: int | None = None
    context_parallel_size: int = 16

    def batch_axis(self, shape: tuple) -> int:
        """Return axis 1 only for DeepSeek/GLM's folded/DP cache row layout."""
        if self.model_family(self.model_type, self.model_architectures) not in (
            KVCacheModelFamily.DEEPSEEK_V4,
            KVCacheModelFamily.GLM,
        ):
            return 0
        return int(len(shape) == 4 and shape[0] == 1 and shape[1] != 1)

    @staticmethod
    def _normalized_model_names(
        model_type: str | None, architectures: tuple[str, ...] | list[str] | None
    ) -> tuple[str, ...]:
        return tuple(
            value.lower().replace("_", "").replace("-", "")
            for value in (model_type, *(architectures or ()))
            if value
        )

    @classmethod
    def model_family(
        cls, model_type: str | None, architectures: tuple[str, ...] | list[str] | None
    ) -> KVCacheModelFamily:
        names = cls._normalized_model_names(model_type, architectures)
        if any("minimaxm3" in value for value in names):
            return KVCacheModelFamily.MINIMAX_M3
        if any("deepseekv4" in value for value in names):
            return KVCacheModelFamily.DEEPSEEK_V4
        if any("glmmoedsa" in value for value in names):
            return KVCacheModelFamily.GLM
        return KVCacheModelFamily.GENERIC

    @classmethod
    def is_minimax_m3(
        cls, model_type: str | None, architectures: tuple[str, ...] | list[str] | None
    ) -> bool:
        return (
            cls.model_family(model_type, architectures) == KVCacheModelFamily.MINIMAX_M3
        )

    @classmethod
    def is_deepseek_v4(
        cls, model_type: str | None, architectures: tuple[str, ...] | list[str] | None
    ) -> bool:
        return (
            cls.model_family(model_type, architectures)
            == KVCacheModelFamily.DEEPSEEK_V4
        )

    @classmethod
    def is_kv_cache_binding(
        cls,
        binding_name: str,
        model_family: KVCacheModelFamily,
        *,
        use_legacy_slicing_spec: bool,
        generic_prefix: str,
    ) -> bool:
        name = binding_name.lower()
        if model_family == KVCacheModelFamily.MINIMAX_M3:
            return name.startswith(("past_key", "past_value", "index_key"))
        if model_family == KVCacheModelFamily.DEEPSEEK_V4:
            return cls._deepseek_kind(name, layer=0) is not None
        if model_family == KVCacheModelFamily.GLM:
            return cls._glm_kind(name) is not None
        if use_legacy_slicing_spec:
            return binding_name.startswith(("past_key", "past_value", "index_key"))
        return generic_prefix in binding_name

    @classmethod
    def _deepseek_kind(cls, name: str, layer: int) -> KVCacheKind | None:
        if "sliding_window_kv" in name:
            return KVCacheKind.SWA if layer < 2 else KVCacheKind.HCA0
        if "actual_compressed_kv" in name:
            return KVCacheKind.HCA1
        if "compressor_kv_buffer" in name:
            return KVCacheKind.HCA2
        if "compressor_gate_buffer" in name:
            return KVCacheKind.HCA3
        if "local_kv_cache" in name:
            return KVCacheKind.CSA0
        if "compressed_kv_cache" in name:
            return KVCacheKind.CSA1
        if "indexer_kv_cache" in name:
            return KVCacheKind.CSA2
        if "compressor_kv_state" in name or "compressor_score_state" in name:
            return KVCacheKind.CSA3
        if "indexer_kv_state" in name or "indexer_score_state" in name:
            return KVCacheKind.CSA4
        return None

    @classmethod
    def _glm_kind(cls, name: str) -> KVCacheKind | None:
        if "indexer_key" in name:
            return KVCacheKind.INDEX
        if "compressed_kv" in name:
            return KVCacheKind.GLM_CKV
        if "k_pe" in name:
            return KVCacheKind.GLM_KPE
        return None

    @classmethod
    def classify(
        cls,
        binding_name: str,
        *,
        model_type: str | None = None,
        architectures: tuple[str, ...] | list[str] | None = None,
        layer_types: tuple[str, ...] | list[str] | None = None,
    ) -> KVCacheKind:
        """Classify one QPC binding using its model and layer metadata."""
        name = binding_name.lower()
        if "conv" in name:
            return KVCacheKind.LA_CONV
        if "recurrent" in name:
            return KVCacheKind.LA_RECURRENT
        if "." not in name:
            raise ValueError(
                f"KV binding name is missing a layer index: {binding_name!r}"
            )
        layer_text = name.split(".", 1)[1]
        layer = int(layer_text.split("_")[0])
        layer_types = layer_types or ()

        model_family = cls.model_family(model_type, architectures)
        if model_family == KVCacheModelFamily.MINIMAX_M3:
            if "index_key" in name:
                return KVCacheKind.INDEX
            if layer < len(layer_types) and "sparse" in layer_types[layer].lower():
                return KVCacheKind.MSA
            return KVCacheKind.FA

        if model_family == KVCacheModelFamily.DEEPSEEK_V4:
            kind = cls._deepseek_kind(name, layer)
            if kind is not None:
                return kind
        if model_family == KVCacheModelFamily.GLM:
            kind = cls._glm_kind(name)
            if kind is not None:
                return kind
        return KVCacheKind.FA

    @classmethod
    def from_binding(
        cls,
        binding_name: str,
        model_type: str | None = None,
        architectures: tuple[str, ...] | list[str] | None = None,
        layer_types: tuple[str, ...] | list[str] | None = None,
        native_kv_heads: int = 1,
        index_block_size: int | None = None,
        sliding_window: int | None = None,
        csa_indexer_cp: int = 16,
        hca_compressed_kv_cp: int = 16,
    ) -> "KVCacheInfo":
        """Create per-binding metadata after classifying the binding name."""
        kv_kind = cls.classify(
            binding_name,
            model_type=model_type,
            architectures=architectures,
            layer_types=layer_types,
        )
        model_family = cls.model_family(model_type, architectures)
        transformation = KVCacheTransformation.T0
        if model_family == KVCacheModelFamily.MINIMAX_M3:
            transformation = KVCacheTransformation.T1
        elif model_family == KVCacheModelFamily.DEEPSEEK_V4:
            transformation = {
                KVCacheKind.CSA0: KVCacheTransformation.T2,
                KVCacheKind.CSA1: KVCacheTransformation.T3,
                KVCacheKind.CSA2: KVCacheTransformation.T4,
                KVCacheKind.CSA3: KVCacheTransformation.T3,
                KVCacheKind.CSA4: KVCacheTransformation.T3,
                KVCacheKind.HCA0: KVCacheTransformation.T2,
                KVCacheKind.HCA1: KVCacheTransformation.T4,
                KVCacheKind.HCA2: KVCacheTransformation.T3,
                KVCacheKind.HCA3: KVCacheTransformation.T3,
                KVCacheKind.SWA: KVCacheTransformation.T3,
            }.get(kv_kind, KVCacheTransformation.T0)
        elif model_family == KVCacheModelFamily.GLM:
            transformation = {
                KVCacheKind.INDEX: KVCacheTransformation.T1,
                KVCacheKind.GLM_CKV: KVCacheTransformation.T3,
                KVCacheKind.GLM_KPE: KVCacheTransformation.T3,
            }.get(kv_kind, KVCacheTransformation.T0)
        return cls(
            kv_kind=kv_kind,
            granularity=kv_kind.granularity,
            transformation=transformation,
            model_type=model_type,
            model_architectures=tuple(architectures or ()),
            model_layer_types=tuple(layer_types or ()),
            native_kv_heads=native_kv_heads,
            index_block_size=index_block_size,
            sliding_window=sliding_window,
            context_parallel_size=(
                hca_compressed_kv_cp
                if kv_kind == KVCacheKind.HCA1
                else csa_indexer_cp
                if kv_kind == KVCacheKind.CSA2
                else 1
            ),
        )

    def _t1(self, cache: np.ndarray, cp: int) -> np.ndarray:
        from vllm_qaic.model_loader.m3_kv_layout import (
            attention_cp1_to_cpn,
            index_cp1_to_cpn,
        )

        if cache.ndim == 3:
            cache = cache[:, None]
        _, heads, slots, features = cache.shape
        use_index_layout = self.kv_kind == KVCacheKind.INDEX
        block_size = self.index_block_size if use_index_layout else 1
        if use_index_layout and block_size is None:
            raise ValueError("index_block_size is required for M3 index KV reshaping")
        block_size = block_size or 1
        alignment = cp * block_size
        padded_slots = -(-slots // alignment) * alignment
        if padded_slots != slots:
            cache = np.pad(
                cache,
                ((0, 0), (0, 0), (0, padded_slots - slots), (0, 0)),
            )
        if use_index_layout:
            return index_cp1_to_cpn(cache, cp, block_size, padded_slots, features)
        return attention_cp1_to_cpn(cache, cp, heads, padded_slots // cp, features)

    def native_shape(self, decode_shape: tuple) -> tuple:
        if self.transformation == KVCacheTransformation.T1 and self.kv_kind in (
            KVCacheKind.FA,
            KVCacheKind.MSA,
            KVCacheKind.INDEX,
        ):
            batch, _, slots, features = decode_shape
            heads = 1 if self.kv_kind == KVCacheKind.INDEX else self.native_kv_heads
            if heads <= 0 or self.TS % heads:
                raise ValueError(
                    f"M3 KV heads must be a positive divisor of {self.TS}, got {heads}"
                )
            cp = self.TS // heads
            return (batch, heads, slots * cp, features)
        if self.kv_kind in (
            KVCacheKind.CSA0,
            KVCacheKind.CSA1,
            KVCacheKind.CSA2,
            KVCacheKind.CSA3,
            KVCacheKind.CSA4,
            KVCacheKind.HCA0,
            KVCacheKind.HCA1,
            KVCacheKind.HCA2,
            KVCacheKind.HCA3,
            KVCacheKind.SWA,
            KVCacheKind.GLM_CKV,
            KVCacheKind.GLM_KPE,
        ):
            if len(decode_shape) == 4:
                batch, _, slots, features = decode_shape
            elif len(decode_shape) == 3:
                batch, slots, features = decode_shape
            else:
                raise ValueError(f"Unexpected KV shape: {decode_shape}")
            if (
                self.transformation == KVCacheTransformation.T2
                and self.sliding_window is not None
            ):
                slots = self.sliding_window
            return (batch, slots, features)
        return tuple(decode_shape)

    @staticmethod
    def _t2(cache: np.ndarray) -> np.ndarray:
        """Keep the complete local window in a single folded request row."""
        if cache.ndim == 3:
            cache = cache[:, None]
        return np.ascontiguousarray(cache)

    @staticmethod
    def _t3(cache: np.ndarray) -> np.ndarray:
        """Fold one request's state without copying it into other batch rows."""
        return KVCacheInfo._t2(cache)

    @staticmethod
    def _t4(cache: np.ndarray, cp: int, capacity: int) -> np.ndarray:
        """Apply QEff's CP-interleaved slot order within one cache row."""
        if cache.ndim == 4 and cache.shape[1] == 1:
            cache = cache[:, 0]
        batch, slots, features = cache.shape
        if cp <= 0 or capacity % cp != 0 or slots > capacity:
            raise ValueError(
                f"T4 requires capacity divisible by CP and slots <= capacity; "
                f"got capacity={capacity}, CP={cp}, slots={slots}"
            )
        logical_slots = np.arange(slots)
        physical_slots = (logical_slots % cp) * (capacity // cp) + logical_slots // cp
        result = np.zeros((batch, capacity, features), dtype=cache.dtype)
        result[:, physical_slots, :] = cache
        return result[:, None]

    def apply(self, cache: np.ndarray, decode_shape: tuple) -> np.ndarray:
        """Type-check and apply this binding's selected transform."""
        if not isinstance(cache, np.ndarray):
            raise TypeError(
                f"KV transform expects np.ndarray, got {type(cache).__name__}"
            )
        if self.transformation == KVCacheTransformation.T0 or cache.size == 0:
            return cache
        if self.transformation == KVCacheTransformation.T1:
            if cache.ndim == 4 and cache.shape[1] == decode_shape[1]:
                return cache
            heads = cache.shape[1] if cache.ndim == 4 else 1
            if heads <= 0 or self.TS % heads:
                raise ValueError(
                    f"M3 KV heads must be a positive divisor of {self.TS}, got {heads}"
                )
            cp = self.TS // heads
            return self._t1(cache, cp)
        if len(decode_shape) != 4 or cache.ndim not in (3, 4):
            raise ValueError(
                f"Unexpected DeepSeek handoff shapes: {cache.shape} -> {decode_shape}"
            )
        if cache.shape[0] != 1 or (cache.ndim == 4 and cache.shape[1] != 1):
            raise ValueError(
                f"DeepSeek handoff expects one request row, got {cache.shape}"
            )
        if cache.shape[-1] != decode_shape[-1]:
            raise ValueError(
                f"KV feature dimension mismatch: {cache.shape} -> {decode_shape}"
            )
        if self.transformation == KVCacheTransformation.T2:
            result = self._t2(cache)
        elif self.transformation == KVCacheTransformation.T3:
            result = self._t3(cache)
        elif self.transformation == KVCacheTransformation.T4:
            return self._t4(cache, self.context_parallel_size, decode_shape[2])
        else:
            raise ValueError(f"Unsupported KV transform {self.transformation!r}")
        slots = result.shape[2]
        if slots > decode_shape[2] or (
            self.granularity == KVGranularity.FULL and slots != decode_shape[2]
        ):
            raise ValueError(
                f"KV slot dimension mismatch: {cache.shape} -> {decode_shape}"
            )
        return result


def compute_max_decode_tokens(
    speculative_config: "SpeculativeConfig | None",
) -> int:
    if speculative_config is None:
        return 1
    return 1 + speculative_config.num_speculative_tokens


def _clean_config(
    cfg: dict[str, Any] | None,
    vllm_config: "VllmConfig | None" = None,
) -> dict[str, Any]:
    update_cfg: dict[str, Any] = {}
    if cfg is None:
        return {}
    # compiler args
    if "compiler_args" in cfg:
        if cfg["compiler_args"] is not None:
            vl = re.split(r" |\|", cfg["compiler_args"])
            for v in vl:
                v = v.split("=")
                if len(v) == 1:
                    cfg[v[0]] = True
                else:
                    cfg[v[0]] = v[1]
        del cfg["compiler_args"]
    # Fix key names
    _cfg = {}
    for key in cfg:
        key1 = key.lower().replace("-", "_").strip()
        _cfg[key1] = cfg[key]
    cfg = _cfg
    # Clean override config
    for key in cfg:
        value = cfg[key]
        if value is not None:
            # key = key.lower().replace('-','_')
            if isinstance(value, str | bool):
                if (
                    key != "qpc_path"
                    and key != "mdp_load_partition_config"
                    and key != "aic_pmu_recipe"
                    and key != "mdp_dump_partition_config"
                    and key != "mdp_compiler_dump_path"
                    and key != "node_precision_info"
                ):
                    value = str(value).lower()
                value = str(value).strip()
            # Ignore donot update list
            _ignore_list = [
                "ctx_len",
                "batch_size",
                "full_batch_size",
                "num_speculative_tokens",
            ]
            if key in _ignore_list:
                continue
            # specific filters
            # num_device
            if key in ["device_id", "device_group", "device_ids"]:
                if isinstance(value, str):
                    # value = value.replace('[','').replace(']','')
                    # value = value.split(',')
                    value = re.sub(r"[^0-9]", " ", value).strip()
                    value = re.sub(r" +", ",", value).split(",")
                if isinstance(value, int):
                    value = [value]
                value = [int(v) for v in value]
                update_cfg["device_group"] = value
                update_cfg["num_devices"] = len(value)
            # num_cores
            elif key in ["num_cores", "aic_num_cores"]:
                update_cfg["num_cores"] = int(value)
            # num_devices
            elif key in ["num_devices"]:
                update_cfg["num_devices"] = int(value)
            # mxfp6
            elif key in ["mxfp6", "mxfp6_matmul", "mxfp6_en"] or (value == "mxfp6"):
                update_cfg["mxfp6_matmul"] = value not in ["false", "0"]
            # mxint8
            elif key in ["mxint8", "mxint8_en", "mxint8_kv_cache"] or (
                value == "mxint8"
            ):
                update_cfg["mxint8_kv_cache"] = value not in ["false", "0"]
            # node_precision_info:
            #   encode instance  → value is a file path string, pass through as-is
            #   other instances  → value is True/False, convert to bool for
            #                      on-the-fly NPI YAML generation inside qeff
            elif key in ["node_precision_info"]:
                if value.lower() in ("true", "1"):
                    update_cfg["node_precision_info"] = True
                elif value.lower() in ("false", "0"):
                    update_cfg["node_precision_info"] = False
                else:
                    # Treat as a file-system path; preserve the original string.
                    update_cfg["node_precision_info"] = value
            elif key in ["dfs", "aic_enable_depth_first"]:
                update_cfg["aic_enable_depth_first"] = value not in [
                    "false",
                    "0",
                ]
            # mos
            elif key == "mos":
                update_cfg["mos"] = int(value)
            elif key == "mdts_mos":
                update_cfg[key] = int(value)
            # Anything else will pass as it is
            elif value in ["", "true", "1"]:
                update_cfg[key] = True
            elif value in ["false", "0"]:
                update_cfg[key] = False
            elif key == "embed_seq_len":
                if isinstance(value, str):
                    value = value.strip().split(",")
                    value = list(map(int, value))
                elif isinstance(value, int):
                    assert vllm_config is not None, (
                        "vllm_config required for embed_seq_len"
                    )
                    assert value == vllm_config.model_config.max_model_len, (
                        "sequence length should be the same as max_model_len"
                    )
                assert vllm_config is not None, "vllm_config required for embed_seq_len"
                assert vllm_config.model_config.max_model_len in value, (
                    "max_model_len should be passed in embed_seq_len"
                )
                update_cfg["prefill_seq_len"] = value
            elif key in [
                "comp_ctx_lengths_prefill",
                "comp_ctx_lengths_decode",
            ]:
                try:
                    if isinstance(value, str):
                        value = value.strip().split(",")
                    value = list(map(int, value))
                    assert len(value) > 0, f"{key} should be non-empty"
                    assert vllm_config is not None, (
                        "vllm_config required for comp_ctx_lengths"
                    )
                    assert all(
                        v <= vllm_config.model_config.max_model_len for v in value
                    ), (
                        "All values of comp_ctx_lengths must be integers "
                        "and less than max_model_len"
                    )
                    value.sort()
                    update_cfg[key] = value
                except Exception:
                    logger.warning("Compute Context Lengths not found")
            else:  # For other compiler args
                update_cfg[key] = value
    return update_cfg
