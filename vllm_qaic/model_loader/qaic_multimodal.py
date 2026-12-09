# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

import importlib
import inspect
import math
from collections.abc import Iterator, Set

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm_qaic.logger import init_logger
from vllm.model_executor.layers.pooler.abstract import Pooler
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMRoPE,
    SupportsMultiModal,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.tasks import PoolingTask
from vllm.v1.outputs import PoolerOutput
from vllm.v1.pool.metadata import PoolingMetadata
from vllm_qaic.utils.qaic_utils import DFLASH_HYBRID_MODEL_TYPES

from .qaic import QaicCausalLM

logger = init_logger(__name__)


class VisionEncoderPooler(Pooler):
    """
    A dummy pooler to provide get_supported_tasks
    """

    def get_supported_tasks(self) -> Set[PoolingTask]:
        return {"embed"}

    def forward(
        self,
        hidden_states: torch.Tensor,
        pooling_metadata: PoolingMetadata,
    ) -> PoolerOutput:
        raise NotImplementedError


class QaicMultiModal(QaicCausalLM, SupportsMultiModal, SupportsMRoPE):
    """
    Subclass of QaicCausalLM that adds multimodal (vision/audio) and MRoPE
    processing support.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
    ) -> None:
        super().__init__(vllm_config)

        model_config = vllm_config.model_config
        override_qaic_config = (vllm_config.additional_config or {}).get(
            "override_qaic_config", {}
        )

        if self.is_pooling_model:
            self.is_vision_encoder = "skip_vision" not in override_qaic_config

            # TODO: need to update if we can support reranker
            # TODO: Add additional args for vision embedding models
            self._pooler = VisionEncoderPooler()

        self.default_mm_kwargs: dict[str, np.ndarray] | None = None
        self.video_pruning_rate: float | None = getattr(
            model_config.multimodal_config, "video_pruning_rate", None
        )  # used by iter_mm_grid_hw / iter_mm_grid_thw
        self.mm_input_info: dict[str, tuple[list[int], np.dtype]] = {}
        self.mm_output_info: dict[str, tuple[list[int], np.dtype]] = {}
        self.is_dflash_vlm = self.is_dflash_target
        self.dflash_hybrid = self._is_dflash_hybrid()
        self._dflash_decode_slots: np.ndarray | None = None

        if self.uses_mrope:
            # QEfficient requires position ids to be (4, batch_size, seq_len)
            self.pad: np.ndarray = np.tile(self.pad, (4, 1))
            self.decode_batch_inputs["position_ids"] = np.tile(
                self.decode_batch_inputs["position_ids"], (4, 1, 1)
            )
        self.is_qwenvl = self.config.model_type in (
            "qwen2_5_vl",
            "qwen3_vl",
            "qwen3_vl_moe",
            "qwen3_5",
            "qwen3_5_moe",
        )

    def _is_dflash_hybrid(self) -> bool:
        """Return whether Qwen3.5 DFlash accepted-prefix replay is enabled."""
        model_type = self.config.model_type
        if not (self.is_dflash_vlm and model_type in DFLASH_HYBRID_MODEL_TYPES):
            return False
        # Prefix replay buffers use the (4, batch, seq) M-RoPE position layout.
        if not self.uses_mrope:
            raise ValueError(
                f"{model_type} DFlash requires an M-RoPE checkpoint "
                "(text_config rope_parameters.mrope_section)."
            )
        return True

    def _load_multimodal(self) -> None:
        mm_input_names = [
            "pixel_values",
            "input_features",
            "feature_lengths",
            "vision_embeds",
            "image_position_ids",
        ]
        for input_name in mm_input_names:
            if result := self.get_io_shape_and_dtype(input_name):
                self.mm_input_info[input_name] = (result[0], result[1])
        mm_output_names = ["vision_embeds", "deepstack_features"]
        for output_name in mm_output_names:
            if result := self.get_io_shape_and_dtype(output_name, is_input=False):
                self.mm_output_info[output_name] = (result[0], result[1])

        if "image_idx" in self.session.input_names:
            self.default_mm_kwargs = {
                "image_idx": np.array([[0]], dtype=np.int64),
                "image_idx_output": np.array([[0]], dtype=np.int64),
            }
            if "mm_token_type_ids" in self.session.input_names:
                # CCL prefill specializations require a mask matching the
                # prefill batch and sequence dimensions.
                mm_token_type_shape = (
                    (
                        (self.prefill_bsz, self.prefill_seq_len)
                        if self.comp_ctx_lengths_prefill is not None
                        else (1, 1)
                    )
                    if self.session.cluster_id == "prefill"
                    else (self.decode_bsz, 1)
                )
                self.default_mm_kwargs["mm_token_type_ids"] = np.zeros(
                    mm_token_type_shape, dtype=np.int64
                )
            self.decode_batch_inputs.update(self.default_mm_kwargs)

        if self.is_dflash_vlm:
            self._validate_dflash_vlm_qpc()
            self._load_multimodal_dflash_vlm()

        if self.dflash_hybrid:
            self._load_multimodal_dflash_hybrid(self.max_decode_tokens)

        if "input_features" in self.mm_input_info:
            input_features_shape, input_features_dtype = self.mm_input_info[
                "input_features"
            ]
            decode_shape = input_features_shape.copy()
            decode_shape[-1] = 1
            self.default_mm_kwargs = {
                "input_features": np.zeros(decode_shape, dtype=input_features_dtype),
            }
            if "feature_lengths" in self.mm_input_info:
                feature_lengths_shape, feature_lengths_dtype = self.mm_input_info[
                    "feature_lengths"
                ]
                self.default_mm_kwargs["feature_lengths"] = np.ones(
                    feature_lengths_shape, dtype=feature_lengths_dtype
                )
            self.decode_batch_inputs.update(self.default_mm_kwargs)

    def _validate_dflash_vlm_qpc(self) -> None:
        """Reject stale QPCs before initializing DFlash VLM decode buffers."""
        # Reject stale QPCs: verification needs B tokens, or 2B for
        # Qwen3.5's accepted-prefix commit plus new verification block.
        block_size = self.max_decode_tokens
        input_shapes = self._get_binding_shapes("input_ids")
        decode_width = block_size * (2 if self.dflash_hybrid else 1)
        # Prefill stays per request; verification uses the full decode batch.
        required_shapes = {(1, self.prefill_seq_len), (self.decode_bsz, decode_width)}
        if not required_shapes.issubset(map(tuple, input_shapes)):
            raise ValueError(f"QPC needs input shapes {sorted(required_shapes)}.")
        if self.decode_bsz > 1 and "batch_index" not in self.session.input_names:
            raise ValueError("Batched DFlash VLM QPC requires batch_index.")
        logits_shapes = self._get_binding_shapes("logits", is_input=False)
        # Rejection sampling needs full vocabulary logits, not token IDs
        # from a QPC compiled with greedy sampling.
        if not logits_shapes or any(
            len(shape) != 3 or shape[-1] != self.vocab_size for shape in logits_shapes
        ):
            raise ValueError("DFlash target QPC must return vocabulary logits.")
        # The 2B-token verification specialization itself must return B logits.
        verify_shapes = (
            (self.decode_bsz, decode_width),
            (self.decode_bsz, block_size, self.vocab_size),
        )
        if self.dflash_hybrid and (
            len(input_shapes) != len(logits_shapes)
            or verify_shapes
            not in {
                (tuple(ids), tuple(logits))
                for ids, logits in zip(input_shapes, logits_shapes, strict=True)
            }
        ):
            raise ValueError(
                "Qwen3.5 DFlash QPC needs block-sized verification logits in the "
                f"{decode_width}-token verification specialization; recompile the "
                f"target with dflash block_size={block_size}."
            )

    def _load_multimodal_dflash_vlm(self) -> None:
        """Initialize DFlash VLM decode token-type masks."""
        for decode_k, inputs in self.decode_batch_inputs_by_k.items():
            if "mm_token_type_ids" in self.session.input_names:
                inputs["mm_token_type_ids"] = np.zeros(
                    (self.decode_bsz, decode_k + 1), dtype=np.int64
                )
        if self.config.model_type == "gemma4":
            text_config = self.config.text_config
            capacity = min(
                self.ctx_len,
                text_config.sliding_window
                + max(self.prefill_seq_len, self.max_decode_tokens)
                - 1,
            )
            for index, kind in enumerate(text_config.layer_types):
                if kind != "sliding_attention":
                    continue
                name = f"past_key.{index}"
                name = next(
                    (
                        candidate
                        for candidate in self.session.input_names
                        if candidate == name or candidate.startswith(f"{name}_")
                    ),
                    name,
                )
                shapes = self._get_binding_shapes(name)
                if not shapes or any(
                    len(shape) != 4 or shape[2] < capacity for shape in shapes
                ):
                    raise ValueError(
                        f"Recompile Gemma4 DFlash QPC: {name} requires cache "
                        f"capacity >= {capacity}; found {shapes}."
                    )

    def _load_multimodal_dflash_hybrid(self, block_size: int) -> None:
        """Initialize accepted-prefix commit and verification buffers for Qwen3.5."""
        decode_width = 2 * block_size
        if "cache_commit" not in self.session.input_names:
            raise ValueError("Qwen3.5 DFlash target QPC must expose cache_commit.")
        if self.default_mm_kwargs is None:
            raise ValueError("Qwen3.5 DFlash target QPC must expose image_idx.")
        if self._prefill_hidden_scratch is None:
            raise ValueError("Qwen3.5 DFlash needs a prefill hidden-state buffer.")
        # This QPC retains one conv/recurrent state per request and layer, not
        # upstream's per-token speculative state slots. One decode call replays
        # the accepted prefix and verifies the new block, retaining the state
        # after the prefix. Prefill commits all valid tokens.
        self.default_mm_kwargs["cache_commit"] = np.ones((1,), dtype=np.int64)
        for inputs in self.decode_batch_inputs_by_k.values():
            inputs.update(
                cache_commit=np.zeros((1,), dtype=np.int64),
                input_ids=np.zeros((self.decode_bsz, decode_width), dtype=np.int64),
                position_ids=np.full(
                    (4, self.decode_bsz, decode_width), -1, dtype=np.int64
                ),
            )
            if "mm_token_type_ids" in inputs:
                inputs["mm_token_type_ids"] = np.zeros_like(inputs["input_ids"])
        self._dflash_prefix_ids = np.zeros(
            (self.full_batch_size, block_size), dtype=np.int64
        )
        self._dflash_prefix_positions = np.full(
            (4, self.full_batch_size, block_size), -1, dtype=np.int64
        )
        self._dflash_decode_hidden = np.empty(
            (self.decode_bsz, decode_width, self.tlm_hidden_size),
            dtype=self._prefill_hidden_scratch.dtype,
        )

    def queue_dflash_prefix(self, sampled_token_ids: list[list[int]]) -> None:
        """Stage the accepted prefix after sampling; the next decode commits it."""
        slots = self._dflash_decode_slots
        self._dflash_decode_slots = None
        if slots is None:
            return
        if len(sampled_token_ids) > len(slots):
            raise ValueError("Accepted prefixes exceed the verification batch size.")
        inputs = self.decode_batch_inputs_by_k[self.active_k]
        block_size = self.max_decode_tokens
        # N sampled outputs commit the previous seed and N-1 accepted drafts.
        # The sampled replacement/bonus token belongs to the next verification.
        for row, slot in enumerate(slots):
            count = len(sampled_token_ids[row]) if row < len(sampled_token_ids) else 0
            if count > block_size:
                raise ValueError("Accepted prefix exceeds the verified block.")
            self._dflash_prefix_ids[slot] = inputs["input_ids"][row, -block_size:]
            self._dflash_prefix_positions[:, slot] = inputs["position_ids"][
                :, row, -block_size:
            ]
            self._dflash_prefix_positions[:, slot, count:] = -1

    def _to_np(
        self,
        t,
        dtype: np.dtype | None = None,
        binding_name: str | None = None,
    ) -> np.ndarray | list[np.ndarray]:
        """
        Convert a tensor, numpy array, or list thereof to numpy array(s).
        - Single tensors/arrays are converted directly.
        - Single-element lists are unwrapped before conversion.
        - Multi-element lists are converted element-wise.
        If `dtype` is specified, the result is cast to that dtype
        (in-place if possible).
        """
        if isinstance(t, list):
            if len(t) == 1:
                return self._to_np(t[0], dtype, binding_name)
            return [self._to_np(item, dtype, binding_name) for item in t]

        if isinstance(t, torch.Tensor):
            if (
                self.session.is_bfloat16_binding(binding_name)
                and t.dtype == torch.bfloat16
            ):
                # NumPy cannot materialize BF16; keep numerical values in FP32
                # until QAICInferenceSession packs the LRT input.
                return t.float().numpy()
            t = t.numpy()

        array = np.asarray(t)
        if self.session.is_bfloat16_binding(binding_name):
            # A NumPy float16 array at this boundary is raw BF16 storage from a
            # QPC output. Preserve its bits for direct language-QPC handoff.
            if array.dtype == np.float16:
                return array
            return array.astype(np.float32, copy=False)
        if dtype is not None:
            return array.astype(dtype, copy=False)
        return array

    def _pad_or_crop(
        self,
        tensor: torch.Tensor,
        target_dims: list | tuple,
        dtype: np.dtype,
        binding_name: str | None = None,
    ) -> np.ndarray:
        """
        Pad or crop a tensor to the specified target dimensions, returning
        a numpy array directly to avoid an extra intermediate torch tensor.

        Padding is the expected operation in practice; cropping is supported
        as a fallback to prevent server crashes in unexpected edge cases.
        """
        if any(s > t for s, t in zip(tensor.shape, target_dims, strict=False)):
            logger.warning(
                "Tensor shape %s exceeds target dimensions %s; cropping will occur. "
                "This may indicate a misconfiguration.",
                list(tensor.shape),
                list(target_dims),
            )
        slices = tuple(
            slice(0, min(s, t)) for s, t in zip(tensor.shape, target_dims, strict=False)
        )
        if self.session.is_bfloat16_binding(binding_name):
            source = tensor.float() if tensor.dtype == torch.bfloat16 else tensor
            source_array = source.detach().cpu().numpy()
            # Preserve raw BF16 storage when padding a vision-QPC output.
            output_dtype = (
                np.float16 if source_array.dtype == np.float16 else np.float32
            )
            padded = np.zeros(target_dims, dtype=output_dtype)
            padded[slices] = source_array[slices]
            return padded

        padded = np.zeros(target_dims, dtype=dtype)
        padded[slices] = tensor[slices]
        return padded

    def _process_vision_embeds(
        self, image_embeds: torch.Tensor, mm_kwargs: dict[str, np.ndarray]
    ) -> None:
        """
        Process image embeddings into the format expected by the model session.

        Retrieves the expected shapes and dtype for 'vision_embeds' from
        `self.mm_input_info`, where each entry is a tuple of (shape, dtype).
        The embeddings are optionally reshaped, padded, or cropped to match the
        expected shape, then cast to the expected dtype. DeepStack features, if
        extracted, are processed similarly. Populates `mm_kwargs` with
        'vision_embeds' and optionally 'deepstack_features'.
        """
        if (embed_info := self.mm_input_info.get("vision_embeds")) is None:
            logger.warning_once(
                "Vision embeddings are missing from session input names. "
                "This is unexpected and may indicate a compiler regression."
            )
            mm_kwargs["vision_embeds"] = image_embeds.numpy()
            return

        embed_shape, embed_dtype = embed_info  # unpack (list[int], dtype)
        while image_embeds.ndim < len(embed_shape):
            image_embeds = image_embeds.unsqueeze(0)

        deepstack_features, image_embeds, deepstack_dims = (
            self._maybe_extract_deepstack_features(image_embeds, embed_shape)
        )

        # Flatten embeddings if needed
        if image_embeds.shape[0] != 1 and embed_shape[0] == 1:
            image_embeds = image_embeds.reshape(
                1, math.prod(image_embeds.shape[:-1]), image_embeds.shape[-1]
            )
            if deepstack_features is not None:
                deepstack_features = deepstack_features.reshape(
                    deepstack_features.shape[0],
                    1,
                    image_embeds.shape[1],
                    image_embeds.shape[2],
                )

        # Reshape if possible, otherwise pad or crop
        if list(image_embeds.shape) != embed_shape:
            if math.prod(image_embeds.shape) == math.prod(embed_shape):
                image_embeds = image_embeds.reshape(embed_shape)
                if deepstack_features is not None:
                    deepstack_features = deepstack_features.reshape(deepstack_dims)
            else:
                image_embeds = self._pad_or_crop(image_embeds, embed_shape, embed_dtype)
                if deepstack_features is not None and deepstack_dims is not None:
                    deepstack_features = self._pad_or_crop(
                        deepstack_features, deepstack_dims, embed_dtype
                    )

        mm_kwargs["vision_embeds"] = self._to_np(
            image_embeds, embed_dtype, binding_name="vision_embeds"
        )
        if deepstack_features is not None:
            mm_kwargs["deepstack_features"] = self._to_np(
                deepstack_features,
                embed_dtype,
                binding_name="deepstack_features",
            )

    def _init_vision_outputs(
        self, mm_input: dict[str, np.ndarray], num_mm_inputs: int
    ) -> list[dict[str, np.ndarray]]:
        """
        Initialize output arrays for vision_embeds (and optionally
        deepstack_features and image_grid_thw).

        For Qwen2.5VL / Qwen3VL multi-resolution inputs,
        Different image sizes produce vision_embeds of different sequence lengths.
        The number of vision tokens after spatial merging is:
            grid_t * grid_h * grid_w / spatial_merge_size²
        With the default spatial_merge_size of 2 the divisor is 4, so each
        placeholder has shape (prefill_bsz, prod(grid_thw[i]) // 4, hidden_size).

        For Qwen3VL models with DeepStack, a matching deepstack_features placeholder
        of shape (num_deepstack, prefill_bsz, num_vision_tokens, hidden_size) is
        also allocated.

        image_grid_thw is replaced with empty arrays of the correct shape because
        QEfficient only reads its dimensions, not its values.

        For other cases, init output arrays based on the fixed session output size.
        """
        mm_output = []
        if "image_grid_thw" in mm_input:
            image_grid_thw = mm_input["image_grid_thw"]
            if hasattr(self.config, "hidden_size"):
                hidden_size = self.config.hidden_size
            else:
                hidden_size = self.config.text_config.hidden_size
            dtype = self.mm_output_info["vision_embeds"][1]
            spatial_merge_size = self.config.vision_config.spatial_merge_size
            deepstack_visual_indexes = getattr(
                getattr(self.config, "vision_config", None),
                "deepstack_visual_indexes",
                None,
            )
            image_grid_thw_per_image = []
            for i in range(num_mm_inputs):
                embed = np.empty(
                    (
                        self.prefill_bsz,
                        np.prod(image_grid_thw[i])
                        // spatial_merge_size
                        // spatial_merge_size,
                        hidden_size,
                    ),
                    dtype=dtype,
                )
                single_output = {"vision_embeds": embed}
                if deepstack_visual_indexes is not None:
                    num_deepstack = len(deepstack_visual_indexes)
                    single_output["deepstack_features"] = np.empty(
                        (num_deepstack,) + embed.shape, dtype=dtype
                    )
                mm_output.append(single_output)

                image_grid_thw_per_image.append(
                    np.empty(
                        np.insert(image_grid_thw[i], 0, 1), dtype=image_grid_thw.dtype
                    )
                )
            mm_input["image_grid_thw"] = image_grid_thw_per_image
        else:
            mm_output = [
                {k: np.empty(v[0], dtype=v[1]) for k, v in self.mm_output_info.items()}
                for _ in range(num_mm_inputs)
            ]
        return mm_output

    def parse_and_validate_multimodal_raw_input(
        self, **kwargs: object
    ) -> tuple[dict[str, np.ndarray], int]:
        # Assumption: for all VLMs other than Qwen2.5VL and Qwen3VL,
        # QPC is compiled with only one specialization
        if "pixel_values_flat" in kwargs:
            # InternVL: split flat tensor by num_patches per image
            image_num_patches = kwargs["image_num_patches"]
            if isinstance(image_num_patches, torch.Tensor):
                image_num_patches = image_num_patches.tolist()
            pixel_values_list = list(
                torch.split(kwargs["pixel_values_flat"], image_num_patches, dim=0)
            )
            # Ideally we should support InternVL multi-resolution
            # by creating specializations for all num_patches
            # between min_dynamic_patch and max_dynamic_patch
            # However currently it's not supported, thus padding
            target_dims, dtype = self.mm_input_info["pixel_values"]
            kwargs["pixel_values"] = [
                self._pad_or_crop(pv, target_dims, dtype)
                if list(pv.shape) != target_dims
                else pv
                for pv in pixel_values_list
            ]
            # Track the actual (unpadded) patch count per image so that
            # _pixels_to_features can trim the encoder output back to the
            # actual number of vision tokens.
            kwargs["_actual_num_patches"] = image_num_patches
        elif "pixel_values" in kwargs and "image_grid_thw" in kwargs:
            # Qwen2.5VL / Qwen3VL: split by product of grid dimensions
            assert isinstance(kwargs["image_grid_thw"], torch.Tensor)
            split_sizes = kwargs["image_grid_thw"].prod(dim=-1).tolist()
            kwargs["pixel_values"] = list(
                torch.split(kwargs["pixel_values"], split_sizes, dim=0)
            )
        elif "input_features" in kwargs:
            assert isinstance(kwargs["input_features"], torch.Tensor)
            target_features_shape, target_features_dtype = self.mm_input_info[
                "input_features"
            ]
            input_features = kwargs["input_features"]
            if input_features.ndim == len(target_features_shape) - 1:
                input_features = input_features.unsqueeze(0)
            if (
                input_features.ndim != len(target_features_shape)
                or list(input_features.shape[:-1]) != target_features_shape[:-1]
            ):
                raise ValueError(
                    "Input feature batch/mel dimensions must match the QPC "
                    f"binding {target_features_shape[:-1]}; got "
                    f"{list(input_features.shape)}. Only time padding is supported."
                )
            if input_features.shape[-1] == 0:
                raise ValueError("Input features must contain at least one frame.")
            if input_features.shape[-1] > target_features_shape[-1]:
                raise ValueError(
                    "Input feature length exceeds the QPC encoder binding: "
                    f"got {input_features.shape[-1]}, maximum is "
                    f"{target_features_shape[-1]}."
                )
            if "feature_lengths" in self.mm_input_info:
                target_lengths_shape, target_lengths_dtype = self.mm_input_info[
                    "feature_lengths"
                ]
                if "length" not in kwargs:
                    raise ValueError(
                        "The QPC binding requires processor-provided lengths."
                    )
                feature_lengths = np.asarray(self._to_np(kwargs.pop("length")))
                if not np.issubdtype(feature_lengths.dtype, np.integer):
                    raise ValueError("Feature lengths must have an integer dtype.")
                if feature_lengths.ndim == 0:
                    feature_lengths = feature_lengths[None]
                if list(feature_lengths.shape) != target_lengths_shape:
                    raise ValueError(
                        f"Feature length shape {list(feature_lengths.shape)} must "
                        f"match the QPC binding {target_lengths_shape}."
                    )
                if np.any(feature_lengths < 0) or np.any(
                    feature_lengths > input_features.shape[-1]
                ):
                    raise ValueError(
                        "Feature lengths must be between zero and the original "
                        f"physical feature width {input_features.shape[-1]}."
                    )
                kwargs["feature_lengths"] = feature_lengths.astype(
                    target_lengths_dtype, copy=False
                )
            elif input_features.shape[-1] != target_features_shape[-1]:
                raise ValueError(
                    "Input features without a feature_lengths binding must "
                    "match the QPC feature width: "
                    f"got {input_features.shape[-1]}, expected "
                    f"{target_features_shape[-1]}. Prepare fixed-width features "
                    "with the model's feature extractor."
                )
            # Shape and overflow checks above permit time padding only, never
            # the shared helper's cropping fallback. Keep original validity.
            kwargs["input_features"] = self._pad_or_crop(
                input_features,
                target_features_shape,
                target_features_dtype,
                binding_name="input_features",
            )
        # Gemma4: vLLM processor outputs position IDs as "pixel_position_ids"
        # but the QPC binding is named "image_position_ids". Rename before filtering.
        if "pixel_position_ids" in kwargs:
            kwargs["image_position_ids"] = kwargs.pop("pixel_position_ids")
        # Determine number of multimodal inputs
        pixel_values = kwargs.get("pixel_values")
        if pixel_values is not None:
            if isinstance(pixel_values, list):
                num_mm_inputs = len(pixel_values)
            elif isinstance(pixel_values, torch.Tensor):
                pixel_values_shape = self.mm_input_info["pixel_values"][0]
                num_mm_inputs = math.prod(pixel_values.shape) // math.prod(
                    pixel_values_shape
                )
            else:
                raise ValueError(f"Unsupported pixel_values type {type(pixel_values)}")
        elif "input_features" in kwargs:
            # QAIC speech models support a single audio input per request.
            num_mm_inputs = 1
        else:
            raise ValueError(f"Unsupported multimodal inputs {kwargs.keys()}")

        # Preserve numerical inputs until QAICInferenceSession packs raw BF16 storage.
        valid_input = {
            k: self._to_np(
                v,
                self.mm_input_info.get(k, (None, None))[1],  # get dtype
                binding_name=k,
            )
            for k, v in kwargs.items()
            if k in self.session.binding_index_map
        }

        # Pass the actual patch counts through to _pixels_to_features using a
        # private key that is not a session binding (so it is never sent to the
        # QPC).  _pixels_to_features pops this key before calling session.np_run().
        if "_actual_num_patches" in kwargs:
            valid_input["_actual_num_patches"] = kwargs["_actual_num_patches"]

        return valid_input, num_mm_inputs

    def _combine_deepstack_features(self, output: dict[str, np.ndarray]) -> np.ndarray:
        """
        Combine vision_embeds and deepstack_features into a single tensor (Qwen3VL).
        """
        assert "deepstack_features" in output and "vision_embeds" in output

        # embeds: (batch_size, vision_size, hidden_size)
        # deepstack_features: (depth_of_deepstack, batch_size, vision_size, hidden_size)
        embeds = output["vision_embeds"]
        deepstack_features = output["deepstack_features"]

        assert embeds.ndim == 3, f"Expected vision_embeds be 3D, got {embeds.ndim}"
        assert deepstack_features.ndim == 4, (
            f"Expected deepstack_features be 4D, got {deepstack_features.ndim}"
        )

        B, V, H = embeds.shape
        D = deepstack_features.shape[0]

        combined = np.empty((B, V, H * (1 + D)), dtype=embeds.dtype)
        combined[..., :H] = embeds
        for i in range(D):
            combined[..., (i + 1) * H : (i + 2) * H] = deepstack_features[i]

        return combined

    def _maybe_extract_deepstack_features(
        self, image_embeds: torch.Tensor, embed_dims: list
    ) -> tuple[torch.Tensor, torch.Tensor, tuple] | tuple[None, torch.Tensor, None]:
        """
        Split deepstack features from the combined embedding tensor (Qwen3VL).
        """
        vis_cfg = getattr(self.config, "vision_config", None)
        if vis_cfg is None or not hasattr(vis_cfg, "deepstack_visual_indexes"):
            return None, image_embeds, None

        if image_embeds.ndim < 2:
            raise ValueError(
                f"Expected at least 2D tensor for deepstack features, "
                f"got {image_embeds.ndim}D"
            )
        B, V = image_embeds.shape[0], image_embeds.shape[1]
        H = embed_dims[-1]
        D = len(vis_cfg.deepstack_visual_indexes)

        deepstack_features = (
            image_embeds[..., H:]
            .reshape(B, V, D, H)
            .permute(2, 0, 1, 3)  # (D, B, V, H)
        )
        deepstack_dims = (D,) + tuple(embed_dims)
        image_embeds = image_embeds[..., :H]

        return deepstack_features, image_embeds, deepstack_dims

    def _pixels_to_features(
        self,
        mm_input: dict[str, np.ndarray],
        mm_output: list[dict[str, np.ndarray]],
        num_mm_inputs: int,
    ) -> list[torch.Tensor]:
        # Pop the actual patch counts if present (set by
        # parse_and_validate_multimodal_raw_input for InternVL).
        actual_num_patches: list[int] | None = mm_input.pop("_actual_num_patches", None)
        features = []
        for i in range(num_mm_inputs):
            # Split batched inputs into per-item dictionaries
            # because vision encoder's batch size = 1
            session_input = {}
            for k, v in mm_input.items():
                if isinstance(v, list):
                    session_input[k] = v[i]
                else:
                    chunk_size = v.shape[0] // num_mm_inputs
                    session_input[k] = v[chunk_size * i : chunk_size * (i + 1)]
            session_input.update(mm_output[i])
            exec_obj_idx = self.session.np_run(session_input, is_prefill=False)
            self.session.complete_inf(exec_obj_idx, is_prefill=False)
            # Keep raw BF16 vision outputs intact for direct language-QPC handoff.
            if len(mm_output[i]) == 1:
                feature = next(iter(mm_output[i].values()))
            elif "deepstack_features" in mm_output[i]:  # For Qwen3VL
                feature = self._combine_deepstack_features(mm_output[i])
            else:
                raise ValueError(
                    f"Unexpected vision encoder outputs: {list(mm_output[i].keys())}. "
                    "Expected either a single output or outputs containing "
                    "'deepstack_features'."
                )

            feature = torch.from_numpy(feature)

            # For models that pad pixel_values to a fixed patch count (e.g.
            # InternVL), the encoder output contains embeddings for the padded
            # patches too.
            # Trim the output to the actual number of vision tokens.
            if actual_num_patches is not None:
                padded_patches = session_input["pixel_values"].shape[0]
                actual_patches = actual_num_patches[i]
                if actual_patches < padded_patches:
                    num_image_token = feature.shape[-2] // padded_patches
                    actual_tokens = actual_patches * num_image_token
                    feature = feature[..., :actual_tokens, :]

            # sanity_check_mm_encoder_outputs requires multimodal embeddings
            # to be a list/tuple of 2D tensors, or a single 3D tensor
            if feature.ndim == 3:
                features.extend([feature[j] for j in range(feature.shape[0])])
            else:
                features.append(feature)
        return features

    def prepare_embedding_mm_kwargs(
        self, mm_embed: torch.Tensor | None
    ) -> dict[str, np.ndarray]:
        mm_kwargs: dict[str, np.ndarray] = {}
        if mm_embed is not None:
            self._process_vision_embeds(mm_embed, mm_kwargs)
        if self.default_mm_kwargs is not None:
            mm_kwargs.update(self.default_mm_kwargs)
        return mm_kwargs

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        if "image_embeds" in kwargs:
            image_embeds = kwargs["image_embeds"]
            if isinstance(image_embeds, torch.Tensor) and image_embeds.ndim == 2:
                # image_embeds is a flat (total_tokens, D) tensor that concatenates
                # all images. Split it per-image using image_grid_thw
                image_grid_thw = kwargs.get("image_grid_thw")
                if (
                    image_grid_thw is not None
                    and isinstance(image_grid_thw, torch.Tensor)
                    and image_grid_thw.ndim == 2
                ):
                    spatial_merge_size = self.config.vision_config.spatial_merge_size
                    sizes = (
                        image_grid_thw.prod(-1)
                        // spatial_merge_size
                        // spatial_merge_size
                    ).tolist()
                    image_embeds = image_embeds.split(sizes)
                else:
                    image_embeds = image_embeds.unsqueeze(0)
            return image_embeds
        if "pixel_values" in kwargs or "pixel_values_flat" in kwargs:
            mm_input, num_mm_inputs = self.parse_and_validate_multimodal_raw_input(
                **kwargs
            )
            if not mm_input:
                return []
            mm_output = self._init_vision_outputs(mm_input, num_mm_inputs)
            return self._pixels_to_features(mm_input, mm_output, num_mm_inputs)
        return []

    # Registry mapping model_type strings to their MRoPE source class.
    # To add support for a new MRoPE model, add an entry here.
    _MROPE_CLASS_REGISTRY: dict[str, tuple[str, str]] = {
        "qwen2_5_vl": (
            "vllm.model_executor.models.qwen2_5_vl",
            "Qwen2_5_VLForConditionalGeneration",
        ),
        "qwen3_vl": (
            "vllm.model_executor.models.qwen3_vl",
            "Qwen3VLForConditionalGeneration",
        ),
        "qwen3_vl_moe": (
            "vllm.model_executor.models.qwen3_vl",
            "Qwen3VLForConditionalGeneration",
        ),
        "qwen3_5": (
            "vllm.model_executor.models.qwen3_5",
            "Qwen3_5ForConditionalGeneration",
        ),
        "qwen3_5_moe": (
            "vllm.model_executor.models.qwen3_5",
            "Qwen3_5MoeForConditionalGeneration",
        ),
    }

    def _get_mrope_source_class(self):
        model_type = self.config.model_type
        entry = self._MROPE_CLASS_REGISTRY.get(model_type)
        if entry is None:
            supported = list(self._MROPE_CLASS_REGISTRY)
            raise ValueError(
                f"Unsupported model type for MRoPE: {model_type!r}. "
                f"Supported types: {supported}. "
                "To add support, register the model in "
                "QaicMultiModal._MROPE_CLASS_REGISTRY."
            )
        module_path, class_name = entry
        module = importlib.import_module(module_path)
        return getattr(module, class_name)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        source_class = self._get_mrope_source_class()
        # The QaicMultiModal wrapper delegates get_mrope_input_positions to the
        # upstream qwen3_vl.py implementation via
        # source_class.get_mrope_input_positions(self, ...). The upstream method
        # internally calls self._get_mrope_input_positions(...), but
        # _get_mrope_input_positions is a private method on the original Qwen3VL
        # class that was not forwarded to the QaicMultiModal wrapper, causing an
        # AttributeError that kills the EngineCore process.
        static_impl = inspect.getattr_static(
            source_class, "_get_mrope_input_positions", None
        )
        if isinstance(static_impl, staticmethod):
            return static_impl.__func__(
                input_tokens=input_tokens,
                mm_features=mm_features,
                config=self.config,
            )
        return source_class.get_mrope_input_positions(self, input_tokens, mm_features)

    def iter_mm_grid_hw(
        self, input_tokens: list[int], mm_features: list[MultiModalFeatureSpec]
    ) -> Iterator[tuple[int, int, int] | tuple[int, int, int, int]]:
        # Helper for Qwen3-VL's get_mrope_input_positions.
        source_class = self._get_mrope_source_class()
        static_impl = inspect.getattr_static(source_class, "_iter_mm_grid_hw", None)
        if isinstance(static_impl, staticmethod):
            return static_impl.__func__(
                input_tokens,
                mm_features,
                video_token_id=self.config.video_token_id,
                vision_start_token_id=self.config.vision_start_token_id,
                vision_end_token_id=self.config.vision_end_token_id,
                spatial_merge_size=self.config.vision_config.spatial_merge_size,
            )
        return source_class.iter_mm_grid_hw(self, input_tokens, mm_features)

    def iter_mm_grid_thw(
        self, mm_features: list[MultiModalFeatureSpec]
    ) -> Iterator[tuple[int, int, int, int, float]]:
        # Helper for Qwen2.5-VL's get_mrope_input_positions.
        source_class = self._get_mrope_source_class()
        return source_class.iter_mm_grid_thw(self, mm_features)
