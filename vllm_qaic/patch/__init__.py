# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

# -------------------------------------------------------------------
# This module manage the patch for vllm. Once a new patch is added in
# vllm-qaic, please add the patch description into this file
# -------------------------------------------------------------------

# What's Patched and how it works:
# --------------------------------
# ** 1. File: patch_config.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.config.cache.CacheConfig
#    Why:
#       Need to add an additional QAIC‑supported CacheDtype: `mxint8`.
#    How:
#       Extend CacheConfig and update _validate_cache_dtype.
#    2. vllm.config.cache.DeviceConfig
#     Why:
#       For QAIC in AOT mode, the torch device should be `cpu` instead of `qaic`.
#     How:
#       Extend DeviceConfig and update __post_init__.
#    3. vllm.config.vllm.VllmConfig
#     Why:
#       QAIC prefill runs its pipeline stages on-device, so vLLM sees PP=1 and
#       limits the batch queue to 2, leaving most of the stages idle.
#     How:
#       Extend VllmConfig and update max_concurrent_batches.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 2. File: patch_parallel_state.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.distributed.parallel_state.GroupCoordinator
#     Why:
#       For QAIC in AOT mode, the torch device should be `cpu` instead of `qaic`.
#     How:
#       Extend GroupCoordinator and update __init__.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 3. File: patch_utils.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.utils.torch_utils.STR_DTYPE_TO_TORCH_DTYPE
#    Why:
#       Need to add an additional QAIC‑supported CacheDtype: `mxint8`.
#    How:
#       Add the corresponding key/value to STR_DTYPE_TO_TORCH_DTYPE.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 4. File: patch_rejection_sampler.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.v1.sample.rejection_sampler.RejectionSampler.forward
#    Why:
#       Skip an unnecessary tensor clone in the greedy-sampling path of the
#       rejection sampler.  For greedy requests with no logprobs, the clone
#       before apply_logits_processors is not needed because
#       raw_target_logits is never read again.  Everything else (logits, not
#       probs, passed to rejection_sample; synthetic/fp64-gumbel options)
#       mirrors upstream.
#    How:
#       Replace RejectionSampler.forward with a QAIC-optimized version.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 5. File: patch_topk_topp_sampler.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p
#    Why:
#       Upstream selects the Triton top-k/top-p kernel implicitly, from
#       HAS_TRITON plus a CUDA-tuned batch-size heuristic (Triton at batch >= 8,
#       PyTorch sort below). On QAIC HAS_TRITON is force-enabled by
#       patch_qaic_triton_import, so the Triton sampler kernel is selected with
#       no way to opt out and no way to exercise it below batch 8.
#    How:
#       Replace apply_top_k_top_p with a version gated solely on
#       VLLM_QAIC_TRITON_TOPK_TOPP (resolved at import via triton_op_enabled):
#       set to 1 -> apply_top_k_top_p_triton at any batch size, otherwise ->
#       apply_top_k_top_p_pytorch. Applies to both PYT and AOT; with the flag
#       off (the default unless VLLM_QAIC_TRITON_ALL_OPS_EN is set), AOT, whose
#       logits are host CPU tensors, gets the PyTorch implementation.
#       VLLM_QAIC_USE_FAST_TOPP=1 swaps that sort for a partial top-k.
#    Note:
#       Applied first, because apply_top_k_top_p is a module-level function that
#       vllm.v1.sample.rejection_sampler (imported by patch_rejection_sampler)
#       and vllm.v1.worker.gpu.sample.{sampler,states} pull in with
#       `from ... import apply_top_k_top_p`, which copies the object into their
#       namespace at import time. None of them is imported yet at this point, so
#       patching the definition site first is enough for all of them.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 6. File: patch_graph_pickler.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. torch.fx._graph_pickler.Options
#   2. torch.fx._graph_pickler.GraphPickler.dumps
#    Why:
#       QAIC uses torch==2.7.0 (CPU-only build), but vllm.compilation.caching
#       imports `Options` from torch.fx._graph_pickler and passes it to
#       GraphPickler.dumps — both of which were only added in torch 2.8.0.
#       Without this shim the EngineCore subprocess crashes at import time.
#    How:
#       If `Options` is absent, inject a compatible dataclass into
#       torch.fx._graph_pickler and wrap GraphPickler.dumps to accept and
#       silently ignore the options argument. No-op on torch >= 2.8.
#    Note:
#       This patch must be applied before vllm.compilation.caching is imported.
#       Because vLLM defaults to fork-based subprocesses, patching here (in the
#       main process before fork) is sufficient.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 7. File: patch_qaic_triton_import.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.triton_utils.HAS_TRITON / triton / tl / tldevice
#    Why:
#       Triton is required to run kernels on the QAIC Triton Backend, but
#       upstream's HAS_TRITON check can end up False even when a usable
#       Triton install is present (e.g. its Triton-CPU-backend check reads
#       `importlib.metadata.version("vllm")`, which raises when vllm is
#       installed under a different distribution name).
#    How:
#       Re-import triton and check for QAIC Triton Backend in
#       triton.backends.backends; if found, re-enable HAS_TRITON and rebind
#       triton/tl/tldevice on vllm.triton_utils to the real modules. Import
#       triton_kernels during QAIC startup and report its actual availability,
#       independently of which model is selected.
#    Note:
#       Must run before any vllm module does
#       `from vllm.triton_utils import ...`, since that binds triton/tl/
#       HAS_TRITON into the importing module's own namespace at that
#       moment. Applied here (during pre_register_and_update) is early
#       enough, since all such imports live under model_executor/layers/
#       and v1/worker/, which only load during model/worker construction.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 8. File: patch_mooncake_connector.py **
#   1. vllm.distributed.kv_transfer.kv_connector.v1.mooncake.
#      mooncake_connector.MooncakeConnectorWorker.__init__
#    Why:
#       QAIC should not query torch.accelerator.current_device_index() while
#       initializing the Mooncake connector worker.
#    How:
#       Temporarily make current_device_index() return 0 during worker init.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 9. File: patch_linear.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.model_executor.layers.linear.UnquantizedLinearMethod.apply
#   2. vllm.model_executor.layers.vocab_parallel_embedding.
#        UnquantizedEmbeddingMethod.apply
#    Why:
#       The linear/GEMM family (QKV/Column/Row/MergedColumn ParallelLinear) and
#       the LM-head/logits matmul do not inherit CustomOp, so they have no
#       forward_oot hook. To route their GEMM to vLLM's Triton kernel
#       (linear_batch_invariant) we must patch their `apply` method.
#    How:
#       Reassign both `apply` methods to a wrapper that calls
#       linear_batch_invariant for all linear layers when
#       VLLM_QAIC_TRITON_LINEAR is set; otherwise use the original
#       dispatch_unquantized_gemm path.
#    Note:
#       Imported only when VLLM_QAIC_TRITON_LINEAR is set (see below). Requires
#       the QAIC platform to implement num_compute_units (matmul_persistent
#       reads it) — added in platform.py.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 10. File: patch_reshape_and_cache.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.v1.attention.ops.triton_reshape_and_cache_flash.
#        triton_reshape_and_cache_flash
#    Why:
#       The wrapper that launches reshape_and_cache_kernel_flash picks its launch
#       parameters per platform: ROCm/XPU get 8 warps x 4 stages, everything else
#       falls into the CUDA branch, which clamps TILE_SIZE via
#       torch.cuda.get_device_capability(). QAIC is neither ROCm nor XPU, so it
#       lands in that branch and the query raises without a CUDA runtime,
#       failing every KV-cache write under the Triton attention backend.
#    How:
#       Re-implement the wrapper without the compute-capability clamp and
#       without the platform branch (both checks are always False on QAIC),
#       using a fixed 16 warps x 4 stages launch config. The kernel and all
#       stride/dtype marshalling are upstream's, unchanged.
#    Note:
#       Imported only when VLLM_QAIC_ENABLE_TRITON_ATTN is set, since that
#       backend is the only caller of this wrapper on QAIC.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 11. File: patch_fp8_scaled_mm.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.model_executor.kernels.linear._POSSIBLE_FP8_KERNELS
#   2. vllm.model_executor.kernels.linear._POSSIBLE_FP8_BLOCK_KERNELS
#    Why:
#       choose_scaled_mm_linear_kernel() selects an fp8 linear kernel with
#       possible_kernels[current_platform._enum]. QAIC's enum is
#       PlatformEnum.OOT, which is absent from every kernel table in
#       vllm.model_executor.kernels.linear, so the lookup raises KeyError
#       before any can_implement() check runs. Registering the kernel class
#       is not sufficient on its own -- the table needs the OOT key.
#    How:
#       Insert PlatformEnum.OOT -> [QaicFP8ScaledMMLinearKernel] into the
#       non-block fp8 kernel table, and
#       PlatformEnum.OOT -> [QaicFP8BlockScaledMMLinearKernel] into the
#       block-scaled table. The two cover the two branches of
#       Fp8LinearMethod.__init__: per-tensor/per-token/per-channel scales, and
#       block-quantized scales (e.g. DeepSeek's [128, 128] weight blocks).
#    Note:
#       QAIC has no per-group fp8 GEMM to call, so the block kernel honours the
#       group scales above the device op, by folding them into fp16 operands
#       before a single fused matmul. That is exact: a block scale is constant
#       along K within a K-tile, so it hoists out of that tile's partial sum.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 12. File: patch_gemma4_dtype.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.model_executor.models.gemma4_mm.Gemma4ForConditionalGeneration.__init__
#    Why:
#       The vision/audio towers are built with AutoModel.from_config(sub_config),
#       which uses the sub-config's own dtype (bf16) and ignores --dtype.
#    How:
#       Set dtype/torch_dtype on the config and its sub-configs to
#       model_config.dtype before calling the original __init__.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 13. File: patch_fused_moe_activation.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.model_executor.layers.fused_moe.fused_moe.apply_moe_activation
#    Why:
#       fused_experts_impl (reached when VLLM_QAIC_TRITON_FUSED_MOE is set)
#       applies the activation between the two expert GEMMs through
#       apply_moe_activation, which for GELU_TANH (Gemma 4) calls the compiled
#       op torch.ops._C.gelu_tanh_and_mul directly. It is not a CustomOp, so
#       forward_oot can't dispatch it, and the op is not built for QAIC.
#    How:
#       fused_moe resolves apply_moe_activation as a module global at call
#       time, so rebind that name to a wrapper that runs GELU_TANH with
#       upstream's PyTorch math (that of GeluAndMul.forward_native,
#       approximate="tanh", computed inline since a CustomOp cannot be built
#       at forward time) and passes every other activation to the original
#       function.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 14. File: patch_fused_moe_sum.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm._custom_ops.moe_sum
#    Why:
#       fused_experts_impl (reached when VLLM_QAIC_TRITON_FUSED_MOE is set)
#       reduces the per-expert outputs over the top-k dim with ops.moe_sum,
#       which calls the compiled op torch.ops._moe_C.moe_sum directly. It is
#       not a CustomOp, so forward_oot can't dispatch it, and the op is not
#       built for QAIC.
#    How:
#       fused_moe resolves ops.moe_sum on the _custom_ops module at call time,
#       so rebind that attribute to a wrapper reproducing the CUDA op's
#       semantics (fp32 accumulation, output overwritten, topk_ids/expert_map
#       slot skipping). PyTorch by default; VLLM_QAIC_TRITON_MOE_SUM routes it
#       to upstream's Triton masked_moe_sum kernel.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 15. File: patch_fused_moe_align.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm._custom_ops.moe_align_block_size
#    Why:
#       fused_experts_impl (reached when VLLM_QAIC_TRITON_FUSED_MOE is set)
#       groups the top-k assignments by expert, padded to the GEMM block size,
#       through moe_align_block_size, whose wrapper calls the compiled op
#       torch.ops._moe_C.moe_align_block_size directly. It is not a CustomOp,
#       so forward_oot can't dispatch it, and the op is not built for QAIC.
#       vLLM has no Triton version of it.
#    How:
#       The wrapper resolves ops.moe_align_block_size on the _custom_ops module
#       at call time, so rebind that attribute to a PyTorch version reproducing
#       the CUDA op's semantics (invalid/unmapped ids dropped, per-expert
#       padding to block_size, sorted_token_ids padded with numel, expert_ids -1
#       past the padded total, num_tokens_post_pad set). The wrapper's buffer
#       allocation and expert_map remapping stay upstream's.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 16. File: patch_empty_cache.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. torch.accelerator.empty_cache
#    Why:
#       Generic cache cleanup assumes PyTorch's CachingDeviceAllocator,
#       while eager QAIC tensors use qaicrt.
#    How:
#       Redirect to torch.qaic.empty_cache when that API is callable and retain
#       the original function. Apply once; skip when no QAIC allocator exists.
#    Note:
#       Imported by QaicPlatform.pre_register_and_update only in PYT mode.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 17. File: patch_oai_triton_experts.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.model_executor.layers.fused_moe.experts.
#        gpt_oss_triton_kernels_moe.OAITritonExperts._make_routing_data / apply
#    Why:
#       The upstream wrappers require BF16 activations and allocate int16
#       routing IDs and int64 remapping output, which are unsuitable for QAIC.
#    How:
#       Replace both methods with QAIC wrappers using the model's activation
#       dtype and int32 indices. Reuse upstream's matmul_ogs kernels, fused
#       SwiGLU, workspace storage and routing-weight reduction.
#    Note:
#       Imported by QaicTritonGptOssMxfp4MoEMethod after triton_kernels is
#       validated, when VLLM_QAIC_TRITON_FUSED_MOE selects GPT-OSS Triton.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 18. File: patch_engine_args.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.engine.arg_utils.EngineArgs.
#        _set_default_chunked_prefill_and_prefix_caching_args
#    Why:
#       Upstream resolves an unset enable_prefix_caching (None) to True for
#       decoder models. QAIC should keep prefix caching off unless the user
#       enables it, for LLM()/EngineArgs as well as the CLI.
#    How:
#       Wrap the method: when enable_prefix_caching is None, set it to False
#       before calling the original. Explicit True/False is left untouched.
#    Note:
#       Must be in place before EngineArgs.create_engine_config resolves
#       defaults; QaicPlatform.pre_register_and_update imports this package at
#       the start of create_engine_config, which is early enough.
#   2. vllm.engine.arg_utils.EngineArgs.create_model_config
#    Why:
#       ModelConfig.__post_init__ resolves dtype="auto" from
#       current_platform.supported_dtypes, and QAIC's supported dtypes depend
#       on the AIC hardware version (AI100: no BF16, AI200: BF16). In AoT
#       mode the device to query comes from additional_config["device_group"],
#       but the platform only receives additional_config later, in
#       check_and_update_config, after the dtype is already fixed.
#    How:
#       Wrap create_model_config to pass self.additional_config to
#       QaicPlatform.set_engine_additional_config before building ModelConfig.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 19. File: patch_mem_utils.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.utils.mem_utils.MemorySnapshot.__post_init__ / measure
#   2. vllm.utils.mem_utils.memory_profiling
#    Why:
#       Upstream measures memory through torch.accelerator.*, which asserts
#       that the allocator is PyTorch's DeviceAllocator. QAIC memory is
#       allocated by qaicrt, so those calls crash.
#    How:
#       Query current_platform instead (current_device, memory_stats,
#       mem_get_info, memory_reserved, empty_cache, reset_peak_memory_stats),
#       falling back to CPU/psutil values when a hook is missing.
#       memory_profiling sets non_kv_cache_memory to the drop in free memory
#       since before_create plus the transient peak headroom: QAIC reports no
#       reserved memory, so adding weights on top would count them twice.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 20. File: patch_block_table.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.v1.worker.block_table.BlockTable.compute_slot_mapping
#    Why:
#       Upstream computes the slot mapping with a @triton.jit kernel, which
#       cannot be launched on QAIC.
#    How:
#       Compute the same mapping with numpy on the host, including the
#       interleaved DCP/PCP layout, pad the remaining slots with PAD_SLOT_ID
#       and copy the result to the device.
#    Note:
#       Imported only when VLLM_QAIC_ENABLE_TRITON_ATTN is not set. The Triton
#       attention backend needs upstream's kernel to feed
#       triton_reshape_and_cache_flash, which patch_reshape_and_cache.py
#       patches instead.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 21. File: __init__.py (inline, at the end of this file) **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.model_executor.warmup.kernel_warmup.qwen_triton_warmup
#    Why:
#       It pre-compiles Triton GDN kernels via triton.next_power_of_2, which
#       Triton 3.x no longer has. On QAIC, GDN runs on Hexagon NSP kernels,
#       not Triton.
#    How:
#       Replace it with a no-op, when present, so kernel_warmup completes.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# ** 22. File: patch_random_sample.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. vllm.v1.sample.ops.topk_topp_sampler.random_sample
#    Why:
#       Upstream draws full-vocabulary exponential noise per row, which is
#       slow on host CPU tensors.
#    How:
#       Replace it with inverse-CDF sampling (one uniform draw per row).
#    Note:
#       Imported only when VLLM_QAIC_USE_CDF_SAMPLER=1. Off by default, since
#       seeded requests get different tokens than upstream.
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# =================

# NOTE: patch_topk_topp_sampler must stay first; it rebinds a module-level
# function whose consumers (vllm.v1.sample.rejection_sampler, imported by
# patch_rejection_sampler) copy it into their own namespace on import.
import vllm_qaic.patch.patch_topk_topp_sampler  # noqa
import vllm_qaic.patch.patch_config  # noqa
import vllm_qaic.patch.patch_parallel_state  # noqa
import vllm_qaic.patch.patch_utils  # noqa
import vllm_qaic.patch.patch_rejection_sampler  # noqa
import vllm_qaic.patch.patch_graph_pickler  # noqa
import vllm_qaic.patch.patch_mem_utils  # noqa
import vllm_qaic.patch.patch_mooncake_connector  # noqa
import vllm_qaic.patch.patch_gemma4_dtype  # noqa
import vllm_qaic.patch.patch_fused_moe_activation  # noqa
import vllm_qaic.patch.patch_fused_moe_sum  # noqa
import vllm_qaic.patch.patch_fused_moe_align  # noqa
import vllm_qaic.patch.patch_engine_args  # noqa

import vllm_qaic.envs as qaic_envs

# The numpy slot-mapping patch bypasses vLLM's Triton slot-mapping kernel. When
# the in-tree Triton attention backend is selected (the flag is enabled and
# Triton is installed), the real Triton slot-mapping kernel must stay live to
# feed slot_mapping into triton_reshape_and_cache_flash, so skip this patch in
# that mode -- and instead patch that wrapper, whose CUDA compute-capability
# query raises on QAIC.
if not qaic_envs.VLLM_QAIC_ENABLE_TRITON_ATTN:
    import vllm_qaic.patch.patch_block_table  # noqa
else:
    import vllm_qaic.patch.patch_reshape_and_cache  # noqa

# Install the dispatcher when the global linear Triton flag is set.
if qaic_envs.VLLM_QAIC_TRITON_LINEAR:
    import vllm_qaic.patch.patch_linear  # noqa

import vllm_qaic.patch.patch_fp8_scaled_mm  # noqa

if qaic_envs.VLLM_QAIC_USE_CDF_SAMPLER:
    import vllm_qaic.patch.patch_random_sample  # noqa

# By default GDN runs on Hexagon NSP kernels, not Triton. qwen_triton_warmup
# pre-compiles Triton GDN kernels via triton.next_power_of_2, which is absent in
# Triton 3.x. Null it out so kernel_warmup completes without error on QAIC.
# With VLLM_QAIC_TRITON_GDN set the GDN layers do run the upstream Triton
# kernels, so the warmup is kept.
if not qaic_envs.VLLM_QAIC_TRITON_GDN:
    import vllm.model_executor.warmup.kernel_warmup as _kw_mod  # noqa: E402

    if hasattr(_kw_mod, "qwen_triton_warmup"):
        _kw_mod.qwen_triton_warmup = lambda *a, **kw: None
