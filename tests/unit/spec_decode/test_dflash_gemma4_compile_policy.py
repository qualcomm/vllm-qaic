# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

from types import SimpleNamespace

import pytest

from vllm_qaic.model_loader.qaic import _get_qaic_compile_config


@pytest.mark.parametrize(
    "role,dflash",
    [(None, False), (None, True), ("kv_producer", False), ("kv_consumer", False)],
)
@pytest.mark.parametrize(
    "model_type,moe",
    [
        ("gemma4", False),
        ("gemma4", True),
        ("qwen3_vl", False),
        ("qwen3_5", False),
        ("qwen3_5_moe", True),
        ("gpt_oss", True),
        ("qwen3", False),
        ("llama", False),
    ],
)
@pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
@pytest.mark.parametrize("compiler_options", [None, False, True])
def test_compile_options_preserve_explicit_overrides(
    monkeypatch, role, dflash, model_type, moe, batch_size, compiler_options
):
    monkeypatch.setattr(
        "vllm_qaic.model_loader.qaic.QAIC_DEVICE_CONFIG",
        {"default": {}, "target": {}, "draft": {}},
    )
    is_vlm = model_type in {"gemma4", "qwen3_vl", "qwen3_5", "qwen3_5_moe"}
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            quantization="mxfp6",
            max_model_len=4096,
            is_multimodal_model=is_vlm,
            hf_config=SimpleNamespace(
                model_type=model_type,
                sliding_window=128,
                text_config=SimpleNamespace(enable_moe_block=moe),
                vision_config=SimpleNamespace(image_size=448),
            ),
            multimodal_config=SimpleNamespace(mm_processor_kwargs={}),
            runner_type="generate",
        ),
        cache_config=SimpleNamespace(
            cache_dtype="auto", num_cpu_blocks=batch_size, enable_prefix_caching=False
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=batch_size),
        kv_transfer_config=SimpleNamespace(kv_role=role) if role else None,
        speculative_config=(
            SimpleNamespace(method="dflash", num_speculative_tokens=15)
            if dflash
            else None
        ),
        additional_config={
            "override_qaic_config": {
                "prefill_seq_len": 128,
                "num_cores": 8,
                "device_group": [0, 1, 2, 3],
            }
        },
    )
    if compiler_options is not None:
        config.additional_config["override_qaic_config"].update(
            node_precision_info=compiler_options,
            use_onnx_subfunctions=compiler_options,
            aic_enable_depth_first=compiler_options,
        )
    if dflash:
        config.additional_config["dflash_cfg"] = {
            "block_size": 16,
            "target_layer_ids": [1, 3],
            "dlm_repo": "draft",
            "tlm_repo": "target",
            "tlm_model_type": model_type,
        }
    result = _get_qaic_compile_config(config, "target" if dflash else "default")
    assert "continuous_batching" not in result.cfg
    assert bool(result.cfg.get("use_onnx_subfunctions")) == bool(compiler_options)
    assert result.cfg["aic_enable_depth_first"] is (
        True if compiler_options is None else compiler_options
    )
    if compiler_options is None:
        assert "node_precision_info" not in result.cfg
    else:
        assert result.cfg["node_precision_info"] is compiler_options
    if dflash:
        assert result.qaic_config["target_layer_ids"] == [1, 3]
        if is_vlm:
            assert result.cfg["split_model_io"] is True
            assert result.cfg["full_batch_size"] == batch_size
            assert result.cfg["batch_size"] == 1
            assert "vision_batch_size" not in result.cfg
        config.kv_transfer_config = None
        draft = _get_qaic_compile_config(config, "draft")
        assert "continuous_batching" not in draft.cfg
        assert bool(draft.cfg.get("use_onnx_subfunctions")) == bool(compiler_options)
