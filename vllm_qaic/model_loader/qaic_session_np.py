# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

import json
import os
import sys
from queue import Queue
from typing import Any

import numpy as np
import torch

from vllm_qaic.logger import init_logger
from vllm_qaic.utils.qaic_utils import KVCacheInfo, KVCacheKind, KVGranularity

try:
    import qaicrt
except ImportError:
    import platform
    import sys

    sys.path.append(f"/opt/qti-aic/dev/lib/{platform.machine()}")
    import qaicrt
try:
    import QAicApi_pb2 as aicapi
except ImportError:
    import sys

    sys.path.append("/opt/qti-aic/dev/python")
import QAicApi_pb2 as aicapi

logger = init_logger(__name__)

# NumPy has no BF16 dtype. Follow QEfficient's raw two-byte storage convention:
# https://github.com/quic/efficient-transformers/blob/90f37b914fb808c3e438a186ff4dfac501fd838a/QEfficient/generation/cloud_infer.py#L105
# LRT receives IEEE BF16 bits in an np.float16 storage view; values in that view
# must never be numerically interpreted as FP16.
BFLOAT16_STORAGE_DTYPE = np.dtype(np.float16)
BFLOAT16_TYPE = getattr(aicapi, "BFLOAT16_TYPE", None)

_MINIMAX_M3_DENSE_LAYER_COUNT = 3


def float_to_bfloat16_storage(values: Any) -> np.ndarray:
    """Return raw BF16 storage compatible with QEfficient and LRT bindings.

    A NumPy float16 value passed to a BF16 binding is already assumed to be a
    raw BF16 storage view, so it is preserved without numeric conversion.
    """
    from_torch = isinstance(values, torch.Tensor)
    if from_torch:
        tensor = values.detach()
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        tensor = tensor.contiguous()
        if tensor.dtype == torch.bfloat16:
            # Tensor.numpy() does not support BF16; expose the unchanged bits.
            return tensor.view(torch.int16).numpy().view(BFLOAT16_STORAGE_DTYPE)
        array = tensor.numpy()
    else:
        array = np.asarray(values)

    array = np.ascontiguousarray(array)
    if not from_torch and array.dtype == BFLOAT16_STORAGE_DTYPE:
        return array
    if not array.flags.writeable:
        array = array.copy()
    # Match QEfficient's numerical-to-BF16 conversion before relabeling raw bytes.
    return (
        torch.from_numpy(array)
        .to(torch.bfloat16)
        .view(torch.int16)
        .numpy()
        .view(BFLOAT16_STORAGE_DTYPE)
    )


def bfloat16_storage_to_float32(values: np.ndarray) -> np.ndarray:
    """Decode raw BF16 storage for a host-side numerical consumer."""
    storage = np.ascontiguousarray(values)
    if storage.dtype != BFLOAT16_STORAGE_DTYPE:
        raise TypeError("Expected an np.float16 raw BF16 storage view")
    return (storage.view(np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


aic_to_np_dtype_mapping = {
    aicapi.FLOAT_TYPE: np.dtype(np.float32),
    aicapi.FLOAT_16_TYPE: np.dtype(np.float16),
    aicapi.INT8_Q_TYPE: np.dtype(np.int8),
    aicapi.UINT8_Q_TYPE: np.dtype(np.uint8),
    aicapi.INT16_Q_TYPE: np.dtype(np.int16),
    aicapi.INT32_Q_TYPE: np.dtype(np.int32),
    aicapi.INT32_I_TYPE: np.dtype(np.int32),
    aicapi.INT64_I_TYPE: np.dtype(np.int64),
    aicapi.INT8_TYPE: np.dtype(np.int8),
}
if BFLOAT16_TYPE is not None:
    aic_to_np_dtype_mapping[BFLOAT16_TYPE] = BFLOAT16_STORAGE_DTYPE
VLLM_QAIC_PREFILL_QUEUE_LEN_ENV = "VLLM_QAIC_PREFILL_QUEUE_LEN"
VLLM_QAIC_ASYNC_SCHEDULING_EXEC_TIMEOUT_ENV = "VLLM_QAIC_ASYNC_SCHEDULING_EXEC_TIMEOUT"
VLLM_KV_CACHE_PREFIX = "vllmKvCache"
VLLM_QAIC_USE_LEGACY_SLICING_SPEC_ENV = "VLLM_QAIC_USE_LEGACY_SLICING_SPEC"
VLLM_QAIC_ENABLE_LRT_DEBUG_ENV = "VLLM_QAIC_ENABLE_LRT_DEBUG"
VLLM_QAIC_DATA_PATH_TIMEOUT_MS_ENV = "VLLM_QAIC_DATA_PATH_TIMEOUT_MS"


class QAICInferenceSession:
    def __init__(
        self,
        qpc_path: str,
        full_batch_size: int,
        device_ids: list[int] | None = None,
        activate: bool = True,
        stages: int | None = 1,
        cluster_id: str | None = None,
        use_async_scheduling: bool = False,
        model_arch_hf: list[str] | None = None,
        model_layer_types: list[str] | None = None,
    ):
        self.stages: int = stages if stages is not None else 1
        self.cluster_id = cluster_id
        self.full_batch_size = full_batch_size

        self.decode_execObj_idx: int | None
        if cluster_id == "decode":
            self.prefill_num_execObj = 0
            self.decode_num_execObj = 1
            self.decode_execObj_idx = 0
        elif cluster_id == "prefill":
            self.prefill_num_execObj = int(
                os.getenv(VLLM_QAIC_PREFILL_QUEUE_LEN_ENV, self.stages + 1)
            )
            self.decode_num_execObj = 0
            self.decode_execObj_idx = None
        else:
            # one additional prefill_exeObj in case of async scheduling
            # so that we can early enqueue to LRT
            prefill_num_execObj = 2 if use_async_scheduling else 1
            self.prefill_num_execObj = int(
                os.getenv(VLLM_QAIC_PREFILL_QUEUE_LEN_ENV, prefill_num_execObj)
            )
            self.decode_num_execObj = 1
            self.decode_execObj_idx = 0
        self.async_scheduling_exec_timeout = int(
            os.getenv(VLLM_QAIC_ASYNC_SCHEDULING_EXEC_TIMEOUT_ENV, 300)
        )

        logger.debug(
            "Async scheduling enabled: %s, number of prefill exec objs: %s,"
            " number of decode exec objs: %s",
            use_async_scheduling,
            self.prefill_num_execObj,
            self.decode_num_execObj,
        )
        self.queue_len = self.prefill_num_execObj + self.decode_num_execObj
        self.execObj = [qaicrt.ExecObj] * (self.queue_len)

        self.prefill_available_exec_objs: Queue[int] = Queue()

        prefill_start = self.decode_num_execObj
        for i in range(prefill_start, prefill_start + self.prefill_num_execObj):
            self.prefill_available_exec_objs.put(i)

        # Load QPC
        if device_ids is not None:
            devices = qaicrt.QIDList(device_ids)
            self.context = qaicrt.Context(devices)
            self.queue = qaicrt.Queue(self.context, device_ids[0])
        else:
            self.context = qaicrt.Context()
            self.queue = qaicrt.Queue(self.context, 0)  # Async API

        # Use Environment variable to enable LRT Debug Logs
        enable_debug_logs = os.getenv(VLLM_QAIC_ENABLE_LRT_DEBUG_ENV, "0") == "1"
        if enable_debug_logs:
            assert (
                self.context.setLogLevel(qaicrt.QLogLevel.QL_DEBUG)
                == qaicrt.QStatus.QS_SUCCESS
            ), "Failed to setLogLevel"
        qpc = qaicrt.Qpc(str(qpc_path))
        # Load IO Descriptor
        iodesc = aicapi.IoDesc()
        status, iodesc_data = qpc.getIoDescriptor()
        assert status == qaicrt.QStatus.QS_SUCCESS, "Failed to getIoDescriptor"
        iodesc.ParseFromString(bytes(iodesc_data))
        self.allowed_shapes = [
            [
                (aic_to_np_dtype_mapping[x.type].itemsize, list(x.dims))
                for x in allowed_shape.shapes
            ]
            for allowed_shape in iodesc.allowed_shapes
        ]
        self.bindings = iodesc.selected_set.bindings
        self.binding_index_map = {
            binding.name: binding.index for binding in self.bindings
        }
        logger.info(
            "QPC input bindings: %s",
            [
                (binding.name, tuple(binding.dims), binding.type)
                for binding in self.bindings
                if binding.dir == aicapi.BUFFER_IO_TYPE_INPUT
            ],
        )
        logger.info(
            "QPC output bindings: %s",
            [
                (binding.name, tuple(binding.dims), binding.type)
                for binding in self.bindings
                if binding.dir == aicapi.BUFFER_IO_TYPE_OUTPUT
            ],
        )

        # Create and load Program
        prog_properties = qaicrt.QAicProgramProperties()
        # MoE models needs high timeout due to expert parallelism
        prog_properties.dataPathTimeoutMs = int(
            os.getenv(VLLM_QAIC_DATA_PATH_TIMEOUT_MS_ENV, 60_000)
        )
        queueProperties = qaicrt.QAicQueueProperties()
        queueProperties.numThreadsPerQueue = 1
        self.queue.initProperties(queueProperties)

        dev_id_non_mq = None
        if device_ids:
            if len(device_ids) == 1:
                dev_id_non_mq = device_ids[0]
            elif len(device_ids) > 1:
                prog_properties.devMapping = ":".join(map(str, device_ids))
        self.program = qaicrt.Program(self.context, dev_id_non_mq, qpc, prog_properties)
        assert self.program.load() == qaicrt.QStatus.QS_SUCCESS, (
            "Failed to load program"
        )
        self.activate_done = False
        if activate:
            self.activate()
        # Create buf_dims
        self.buf_dims = [
            qaicrt.BufferDimensionsVecRef(
                [
                    (
                        aic_to_np_dtype_mapping[binding.type].itemsize,
                        list(binding.dims),
                    )
                    for binding in self.bindings
                ]
            )
            for _ in range(self.queue_len)
        ]

        self.use_legacy_slicing_spec = (
            os.getenv(VLLM_QAIC_USE_LEGACY_SLICING_SPEC_ENV, "0") == "1"
        )
        self.cluster_id = cluster_id
        self.model_layer_types = model_layer_types or []
        normalized_architectures = [
            arch.lower().replace("_", "").replace("-", "")
            for arch in (model_arch_hf or [])
        ]
        self._is_minimax_m3 = any("minimaxm3" in arch for arch in normalized_architectures)
        self._is_deepseek_v4 = any("deepseekv4" in arch for arch in normalized_architectures)

        self.decode_buff_map = []
        for name in self.input_names:
            if self._is_kv_cache_name(name):
                self.decode_buff_map.append((name, self.binding_index_map[name]))

        # Sort by layer number, then alphabetically within each layer.
        # Standard attn: past_key < past_value. MLA: compressed_kv < k_pe.
        def _kv_sort_key(item):
            name = item[0]
            part = name.split(".")[1] if "." in name else "0"
            return int(part.split("_")[0]), name

        self.decode_buff_map.sort(key=_kv_sort_key)

        self.prefill_buff_map = []
        for name in self.output_names:
            if self._is_kv_cache_name(name) and name.endswith("RetainedState"):
                self.prefill_buff_map.append(
                    (
                        name.replace("_RetainedState", ""),
                        self.binding_index_map[name],
                    )
                )
        # sort by layer number grouping keys and values
        self.prefill_buff_map.sort(key=_kv_sort_key)

        self.kv_cache_info = []
        for name, binding_index in self.decode_buff_map:
            self.kv_cache_info.append(self._make_kv_cache_info(name, binding_index))
        if not self.decode_buff_map:
            for name, binding_index in self.prefill_buff_map:
                self.kv_cache_info.append(self._make_kv_cache_info(name, binding_index))
        logger.info("Decode KV bindings: %s", self.decode_buff_map)
        logger.info("Prefill KV bindings: %s", self.prefill_buff_map)
        logger.info("KV cache info: %s", self.kv_cache_info)

        # Hybrid KV detected if more than one KV shape found
        _num_kv_cache_info = len(set(self.kv_cache_info))
        self.is_hybrid_kv = _num_kv_cache_info > 1

        self.kv_slicing_spec_handle = None
        if _num_kv_cache_info:
            buffer_spec_json = (
                self.get_json_for_kv_cache_slicing()
                if not (self.is_hybrid_kv or self._is_minimax_m3)
                else self.get_json_for_full_kv_cache_slicing()
            )
            self.kv_slicing_spec_handle = self.get_slicing_spec_handle(
                buffer_spec_json=buffer_spec_json
            )
        # Each [slots, vocab] history needs its own handle for per-request updates.
        # Host-sampling QPCs omit these bindings, so their handle map stays empty.
        self.penalty_spec_handles = {}
        for name in ("past_repetition_penalty_buffer", "past_presence_penalty_buffer"):
            if name in self.input_names:
                buffer_spec_json = self.get_json_for_repetition_penalty_slicing(name)
                self.penalty_spec_handles[name] = self.get_slicing_spec_handle(
                    buffer_spec_json=buffer_spec_json
                )

        for name in self.output_names:
            if name.startswith("log"):
                self.prefill_buff_map.append((name, self.binding_index_map[name]))

    def _make_kv_cache_info(self, name: str, binding_index: int) -> tuple:
        binding = self.bindings[binding_index]
        kv_shape = tuple(binding.dims)
        kv_type = aic_to_np_dtype_mapping[binding.type]
        kv_size = binding.size
        kv_kind = self._classify_kv_binding(name)
        granularity = kv_kind.granularity
        if self._is_minimax_m3:
            transform_category = "T1"
        elif self._is_deepseek_v4:
            transform_category = {
                KVCacheKind.CSA0: "T2",
                KVCacheKind.CSA1: "T1",
                KVCacheKind.CSA2: "T1",
                KVCacheKind.CSA3: "T3",
                KVCacheKind.CSA4: "T3",
                KVCacheKind.HCA0: "T2",
                KVCacheKind.HCA1: "T1",
                KVCacheKind.HCA2: "T3",
                KVCacheKind.HCA3: "T3",
                KVCacheKind.SWA: "T3",
            }.get(kv_kind)
        else:
            transform_category = None
        return KVCacheInfo(kv_kind, granularity, transform_category).apply(
            kv_shape, kv_type, kv_size
        )

    def _classify_kv_binding(self, name: str) -> KVCacheKind:
        lower_name = name.lower()
        if "conv" in lower_name:
            return KVCacheKind.LA_CONV
        if "recurrent" in lower_name:
            return KVCacheKind.LA_RECURRENT
        part = lower_name.split(".")[1] if "." in lower_name else "0"
        layer = int(part.split("_")[0])
        if self._is_minimax_m3:
            if "index_key" in lower_name:
                return KVCacheKind.INDEX
            if (
                layer < len(self.model_layer_types)
                and "sparse" in self.model_layer_types[layer].lower()
            ):
                return KVCacheKind.MSA
            return KVCacheKind.FA
        if self._is_deepseek_v4:
            if "sliding_window_kv" in lower_name:
                layer_type = (
                    self.model_layer_types[layer].lower()
                    if layer < len(self.model_layer_types)
                    else ""
                )
                return (
                    KVCacheKind.SWA
                    if "sliding" in layer_type or layer < 2
                    else KVCacheKind.HCA0
                )
            if "actual_compressed_kv" in lower_name:
                return KVCacheKind.HCA1
            if "compressor_kv_buffer" in lower_name:
                return KVCacheKind.HCA2
            if "compressor_gate_buffer" in lower_name:
                return KVCacheKind.HCA3
            if "local_kv_cache" in lower_name:
                return KVCacheKind.CSA0
            if "compressed_kv_cache" in lower_name:
                return KVCacheKind.CSA1
            if "indexer_kv_cache" in lower_name:
                return KVCacheKind.CSA2
            if "comp_state" in lower_name or "compressor_kv_state" in lower_name:
                return KVCacheKind.CSA3
            if "idx_state" in lower_name or "indexer_kv_state" in lower_name:
                return KVCacheKind.CSA4
            if "compressor_score_state" in lower_name:
                return KVCacheKind.CSA3
            if "indexer_score_state" in lower_name:
                return KVCacheKind.CSA4
        return KVCacheKind.FA

    def _is_kv_cache_name(self, name: str) -> bool:
        lower_name = name.lower()
        if self._is_minimax_m3 and lower_name.startswith(
            ("past_key", "past_value", "index_key")
        ):
            return True
        if self._is_deepseek_v4 and any(
            token in lower_name
            for token in (
                "sliding_window_kv",
                "actual_compressed_kv",
                "compressor_kv_buffer",
                "compressor_gate_buffer",
                "local_kv_cache",
                "compressed_kv_cache",
                "indexer_kv_cache",
                "comp_state",
                "idx_state",
                "compressor_kv_state",
                "compressor_score_state",
                "indexer_kv_state",
                "indexer_score_state",
            )
        ):
            return True
        if self.use_legacy_slicing_spec:
            return name.startswith(("past_key", "past_value", "index_key"))
        return VLLM_KV_CACHE_PREFIX in name

    def get_json_for_full_kv_cache_slicing(self):
        buffer_specs = []
        for binding in self.bindings:
            name = binding.name
            if self._is_kv_cache_name(name) and name.endswith("_RetainedState"):
                size = aic_to_np_dtype_mapping[binding.type]
                base_name = name.replace("_RetainedState", "")
                kv_kind = self._classify_kv_binding(name)
                dimspec = [
                    {"start": "batch_index" if axis == 0 else 0}
                    for axis in range(len(binding.dims))
                ]
                if kv_kind.granularity == KVGranularity.PARTIAL:
                    ctx_axis = 1 if len(binding.dims) == 3 else 2
                    dimspec[ctx_axis]["start"] = "ctx_start"

                buffer_specs.append(
                    {
                        "Name": f"{base_name}.*",
                        "ElemSize": size.itemsize,
                        "DimSpecs": dimspec,
                    }
                )
        json_spec = {"BufferSpecs": buffer_specs}
        return json.dumps(json_spec)

    def get_json_for_kv_cache_slicing(self):
        # All KVs have same shape/size/type
        assert not self.is_hybrid_kv, (
            "Uniform json spec incompatible with hybrid KV cache"
        )
        size = self.kv_cache_info[0][1]

        if self.use_legacy_slicing_spec:
            json_spec = {
                "BufferSpecs": [
                    {
                        "Name": "past_key.*",
                        "ElemSize": size.itemsize,
                        "DimSpecs": [
                            {"start": "batch_index"},
                            {"start": 0},
                            {"start": "ctx_start"},
                            {"start": 0},
                        ],
                    },
                    {
                        "Name": "past_value.*",
                        "ElemSize": size.itemsize,
                        "DimSpecs": [
                            {"start": "batch_index"},
                            {"start": 0},
                            {"start": "ctx_start"},
                            {"start": 0},
                        ],
                    },
                ]
            }
        else:
            json_spec = {
                "BufferSpecs": [
                    {
                        "Name": f".*{VLLM_KV_CACHE_PREFIX}.*",
                        "ElemSize": size.itemsize,
                        "DimSpecs": [
                            {"start": "batch_index"},
                            {"start": 0},
                            {"start": "ctx_start"},
                            {"start": 0},
                        ],
                    }
                ]
            }
        return json.dumps(json_spec)

    def get_json_for_repetition_penalty_slicing(
        self, buffer_name="past_repetition_penalty_buffer"
    ):
        binding = self.bindings[self.binding_index_map[buffer_name]]
        if len(binding.dims) != 2:
            raise ValueError(
                f"ODS penalty buffer {buffer_name} must have shape [slots, vocab]."
            )
        size = aic_to_np_dtype_mapping[binding.type]
        json_spec = {
            "BufferSpecs": [
                {
                    "Name": buffer_name,
                    "ElemSize": size.itemsize,
                    "DimSpecs": [
                        {"start": "batch_index"},
                        {"start": 0},
                    ],
                }
            ]
        }
        return json.dumps(json_spec)

    def get_slicing_spec_handle(self, buffer_spec_json):
        status, slicingSpecHandle = self.program.createSlicingSpecHandle(
            buffer_spec_json
        )
        assert status == qaicrt.QStatus.QS_SUCCESS, "Failed to create SlicingSpecHandle"
        return slicingSpecHandle

    @property
    def input_names(self) -> list[str]:
        return [
            binding.name
            for binding in self.bindings
            if binding.dir == aicapi.BUFFER_IO_TYPE_INPUT
        ]

    @property
    def output_names(self) -> list[str]:
        return [
            binding.name
            for binding in self.bindings
            if binding.dir == aicapi.BUFFER_IO_TYPE_OUTPUT
        ]

    def get_bindings(self, binding_names: list[str]) -> list[aicapi.IoBinding]:
        bindings: list[aicapi.IoBinding] = [
            binding for binding in self.bindings if binding.name in binding_names
        ]
        return bindings

    def get_bindings_shapes(
        self, binding_name: list[str]
    ) -> dict[str, list[list[int]]]:
        """Function returns all possible shapes of requested buffers

        Args:
            binding_name (List[str]): List of I/O buffer names

        Returns:
            Dict[str, List[List[int]]]: All possible shapes of requested buffers
        """
        result: dict[str, list[list[int]]] = {}
        for name in binding_name:
            try:
                result[name] = []
                idx = self.binding_index_map[name]
            except Exception:
                logger.warning("Unable to find binding: %s", name)
                continue
            for allowed_shaped in self.allowed_shapes:
                result[name].append(allowed_shaped[idx][1])
        return result

    def get_logits_ndim(self) -> int:
        """Returns the number of dimensions of the logits output binding.
        Defaults to 3 if the binding is absent or shapes are unavailable.
        """
        try:
            shapes = self.get_bindings_shapes(["logits"])
            logits_shapes = shapes.get("logits", [])
            if not logits_shapes:
                return 3
            return len(logits_shapes[0])
        except Exception:
            logger.warning("Unable to determine logits ndim, defaulting to 3")
            return 3

    def activate(self):
        self.activate_done = True
        self.program.activate()
        for i in range(self.queue_len):
            self.execObj[i] = qaicrt.ExecObj(self.context, self.program)

    def deactivate(self):
        print("Deactivating qpc..")
        if self.activate_done:
            self.program.deactivate()
            self.activate_done = False

    def is_bfloat16_binding(self, binding_name: str | None) -> bool:
        """Return whether a named QPC binding has BF16 element storage."""
        if binding_name is None or binding_name not in self.binding_index_map:
            return False
        return (
            BFLOAT16_TYPE is not None
            and self.bindings[self.binding_index_map[binding_name]].type
            == BFLOAT16_TYPE
        )

    def _to_lrt_buffer(self, binding_index: int, buffer: Any) -> np.ndarray:
        """Create the contiguous buffer required by a BF16 LRT binding."""
        if (
            BFLOAT16_TYPE is not None
            and self.bindings[binding_index].type == BFLOAT16_TYPE
        ):
            return float_to_bfloat16_storage(buffer)
        return np.ascontiguousarray(buffer)

    def to_host_array(self, binding_name: str, buffer: np.ndarray) -> np.ndarray:
        """Decode a BF16 binding to float32; leave all other bindings unchanged."""
        if self.is_bfloat16_binding(binding_name):
            return bfloat16_storage_to_float32(buffer)
        return buffer

    def get_tuple_list_from_dict(self, dict_in):
        # Convert the buffer_dict to a list of tuples.
        buffer_idx_to_buffer = []
        for buffer_name, buffer in dict_in.items():
            if buffer_name not in self.binding_index_map:
                logger.warning("Buffer: %s not found", buffer_name)
                continue
            buffer_index: int = self.binding_index_map[buffer_name]
            if buffer is None:
                continue
            buffer_idx_to_buffer.append((buffer_index, buffer))
        return buffer_idx_to_buffer

    def extract_outputs(self, input_dict):
        output_dict = dict()
        for bufname in self.output_names:
            if bufname in input_dict:
                output_dict[bufname] = input_dict[bufname]
        return output_dict

    def create_numpy_buffers(self, input_dict, direction, shape, size):
        bufnames = []
        if direction == "in":
            bufnames = [n for n in self.input_names if self._is_kv_cache_name(n)]
        elif direction == "out":
            bufnames = [
                n
                for n in self.output_names
                if self._is_kv_cache_name(n) and n.endswith("_RetainedState")
            ]
        else:
            raise ValueError("invalid buffer direction to create_numpy_buffers")
        for bufname in bufnames:
            if len(shape) == 0:
                input_dict[bufname] = np.array([])
            else:
                input_dict[bufname] = np.zeros(shape=shape, dtype=size)

    def create_numpy_penalty_buffers(self, input_dict, direction, shape, dtype):
        bufnames = []
        if direction == "in":
            bufnames = [
                "past_repetition_penalty_buffer",
                "past_presence_penalty_buffer",
            ]
        elif direction == "out":
            bufnames = [
                "past_repetition_penalty_buffer_RetainedState",
                "past_presence_penalty_buffer_RetainedState",
            ]
        else:
            raise ValueError("invalid buffer direction to create_numpy_penalty_buffers")
        for bufname in bufnames:
            if len(shape) == 0:
                input_dict[bufname] = np.array([])
            else:
                input_dict[bufname] = np.zeros(shape=shape, dtype=dtype)

    def create_output_buffers(self, input_dict, shape, size, buffer_name="logits"):
        if buffer_name not in self.binding_index_map:
            logger.warning("Buffer: %s not found", buffer_name)
            return
        input_dict[buffer_name] = np.empty(shape=shape, dtype=size)

    def set_data_for_kv_handoff(
        self,
        kv_cache_buffers,
        slicing_parameters,
        buff_map: list[tuple[str, int]],
        index=0,
        slicing_spec_handle=None,
    ):
        if len(kv_cache_buffers) == 0 and len(buff_map) == 0:
            return kv_cache_buffers
        return self._set_data_with_slices(
            kv_cache_buffers,
            slicing_parameters,
            slicing_spec_handle
            if slicing_spec_handle is not None
            else self.kv_slicing_spec_handle,
            buff_map,
            index,
        )

    def build_slicing_spec_handle_from_buffers(self, buffers: dict[str, np.ndarray]):
        """Build a BufferSpecs slicing-spec handle sized to each buffer's own
        real shape and keyed to its own plain binding name.
        """
        buffer_specs = []
        for name, array in buffers.items():
            binding = self.bindings[self.binding_index_map[name]]
            elem_type = aic_to_np_dtype_mapping[binding.type]
            shape = array.shape
            dim_specs = [{"start": "batch_index", "size": shape[0]}]
            for axis_size in shape[1:-1]:
                dim_specs.append({"start": 0, "size": axis_size})
            dim_specs.append({"start": 0, "size": shape[-1]})
            kv_kind = self._classify_kv_binding(name)
            if kv_kind in (KVCacheKind.FA, KVCacheKind.MSA, KVCacheKind.INDEX):
                dim_specs[2]["start"] = "ctx_start"
            buffer_specs.append(
                {
                    "Name": name,
                    "ElemSize": elem_type.itemsize,
                    "DimSpecs": dim_specs,
                }
            )
        json_spec = {"BufferSpecs": buffer_specs}
        return self.get_slicing_spec_handle(buffer_spec_json=json.dumps(json_spec))

    def set_data_for_repetition_penalty(
        self,
        repetition_penalty_buffers,
        slicing_parameters,
        index=0,
        buffer_name="past_repetition_penalty_buffer",
    ):
        return self._set_data_with_slices(
            repetition_penalty_buffers,
            slicing_parameters,
            self.penalty_spec_handles[buffer_name],
            [(buffer_name, self.binding_index_map[buffer_name])],
            index,
        )

    def _set_data_with_slices(
        self,
        buffers,
        slicing_parameters,
        slicing_spec_handle,
        buff_map: list[tuple[str, int]],
        index=0,
    ):
        # `buffers` is an ordered collection with one top-level entry per
        # binding in `buff_map`. It may be a list of arrays or a stacked array.
        # Each entry registers one binding's buffer with the exec object.
        assert len(buffers) == len(buff_map) or len(buffers) + 1 == len(buff_map), (
            f"buffer count mismatch: got {len(buffers)} buffers "
            f"but buff_map has {len(buff_map)} entries"
        )
        slices_as_tuple_list = [
            (name[1], buff) for name, buff in zip(buff_map, buffers, strict=False)
        ]
        status, _ = self.execObj[index].setDataWithSlices(
            slices_as_tuple_list, slicing_spec_handle, slicing_parameters
        )
        assert status == qaicrt.QStatus.QS_SUCCESS, "Failed to setDataWithSlices"
        return buffers

    def _make_inputs_contiguous(self, inputs: dict) -> None:
        for name, buffer in inputs.items():
            binding_index = self.binding_index_map.get(name)
            if (
                binding_index is not None
                and BFLOAT16_TYPE is not None
                and self.bindings[binding_index].type == BFLOAT16_TYPE
            ):
                inputs[name] = float_to_bfloat16_storage(buffer)
            else:
                inputs[name] = np.ascontiguousarray(buffer)

    def np_run(
        self,
        inputs: dict[str, Any],
        slicing_parameters: list[tuple[str, int]] | None = None,
        is_prefill=True,
    ) -> int:
        # Will block here if no more exec objects are ready
        logger.debug(
            "Waiting to allocate exec obj for %s", "Prefill" if is_prefill else "Decode"
        )
        if is_prefill:
            exec_obj_idx = self.prefill_available_exec_objs.get(
                timeout=self.async_scheduling_exec_timeout
            )
        else:
            assert self.decode_execObj_idx is not None
            exec_obj_idx = self.decode_execObj_idx

        self._make_inputs_contiguous(inputs)
        # setdata with slices for each instance of the sliceddata
        slices_as_tuple_list = self.get_tuple_list_from_dict(inputs)
        if slicing_parameters is None:
            status = self.execObj[exec_obj_idx].setData(slices_as_tuple_list)
            assert status == qaicrt.QStatus.QS_SUCCESS, "Failed to setDataWithSlices"
        else:
            status, slicingHandle = self.execObj[exec_obj_idx].setDataWithSlices(
                slices_as_tuple_list, self.kv_slicing_spec_handle, slicing_parameters
            )
            assert status == qaicrt.QStatus.QS_SUCCESS, "Failed to setDataWithSlices"
        try:
            assert (
                self.queue.enqueue(self.execObj[exec_obj_idx])
                == qaicrt.QStatus.QS_SUCCESS
            ), "Failed to enqueue"
        except Exception as e:
            logger.error("Error while enqueuing %s", e)
            return 0
        return exec_obj_idx

    def np_run_pipeline(
        self,
        inputs: dict[str, np.ndarray],
        slicing_parameters: list[tuple[str, int]] | None = None,
        last_chunk: bool = False,
        kv_cache_buffers=None,
    ) -> int:
        logger.debug("Waiting to allocate exec_obj for pipeline prefill")
        exec_obj_idx = self.prefill_available_exec_objs.get(
            timeout=self.async_scheduling_exec_timeout
        )
        logger.debug("Got an exec_obj %s", exec_obj_idx)

        if last_chunk:
            assert kv_cache_buffers is not None, (
                "Found None KV buffer to load KV caches"
            )
            batch_index = int(inputs["batch_index"].item())
            self.set_data_for_kv_handoff(
                kv_cache_buffers,
                [("batch_index", batch_index % self.full_batch_size), ("ctx_start", 0)],
                self.prefill_buff_map[:-1],
                exec_obj_idx,
            )

        self._make_inputs_contiguous(inputs)
        slices_as_tuple_list = self.get_tuple_list_from_dict(inputs)

        if slicing_parameters is None:
            status = self.execObj[exec_obj_idx].setData(slices_as_tuple_list)
            assert status == qaicrt.QStatus.QS_SUCCESS, "Failed to setData"
        else:
            slicing_spec_handle = self.kv_slicing_spec_handle
            status, slicingHandle = self.execObj[exec_obj_idx].setDataWithSlices(
                slices_as_tuple_list, slicing_spec_handle, slicing_parameters
            )
            assert status == qaicrt.QStatus.QS_SUCCESS, "Failed to setDataWithSlices"
        assert (
            self.queue.enqueue(self.execObj[exec_obj_idx]) == qaicrt.QStatus.QS_SUCCESS
        ), "Failed to enqueue"

        return exec_obj_idx

    def complete_inf(self, index: int, is_prefill: bool):
        if self.execObj[index].waitForCompletion() != qaicrt.QStatus.QS_SUCCESS:
            error_message = "Failed to run"
            # Print additional error messages for unmatched dimension error
            if self.allowed_shapes:
                error_message += "\n\n"
                error_message += (
                    '(Only if "No matching dimension found" error is present above)'
                )
                error_message += "\nAllowed shapes:"
                for i, allowed_shape in enumerate(self.allowed_shapes):
                    error_message += f"\n{i}\n"
                    for binding, (elemsize, shape), (_, passed_shape) in zip(
                        self.bindings,
                        allowed_shape,
                        self.buf_dims[index],
                        strict=False,
                    ):
                        if passed_shape[0] == 0:
                            if not binding.is_partial_buf_allowed:
                                logger.warning(
                                    "Partial buffer not allowed for: %s", {binding.name}
                                )
                            continue
                        error_message += f"{binding.name}:\t{elemsize}\t{shape}\n"
                error_message += "\n\nPassed shapes:\n"
                for binding, (elemsize, shape) in zip(
                    self.bindings, self.buf_dims[index], strict=False
                ):
                    if shape[0] == 0:
                        continue
                    error_message += f"{binding.name}:\t{elemsize}\t{shape}\n"
            raise ValueError(error_message)
        logger.debug("Releasing exec obj: %s", index)
        if is_prefill:
            self.prefill_available_exec_objs.put(index)
