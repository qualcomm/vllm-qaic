# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Host regressions for the Gemma4 VLM language-QPC compile configuration.

The QAIC runner submits ``prefill_seq_len``-token prefill chunks with the
image embeddings sliced per scheduler step, so the compiled Gemma4 prefill
specialization must match ``prefill_seq_len`` rather than QEfficient's
unchunked ``prefill_seq_len + mm_tokens_per_image`` shape.
"""

import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import vllm_qaic.model_loader.qaic as qaic_model_loader

_MM_TOKENS_PER_IMAGE = 280
_PREFILL_SEQ_LEN = 128
_CTX_LEN = 4096


def _vlm_vllm_config(
    model_type, runner_type="generate", override=None, bidirectional_attention=None
):
    hf_config = SimpleNamespace(
        model_type=model_type,
        text_config=SimpleNamespace(
            use_bidirectional_attention=bidirectional_attention
        ),
        num_attention_heads=32,
        num_key_value_heads=8,
        vision_config=SimpleNamespace(
            image_size=448,
            default_output_length=_MM_TOKENS_PER_IMAGE,
            pooling_kernel_size=3,
        ),
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            quantization=None,
            max_model_len=_CTX_LEN,
            runner_type=runner_type,
            is_multimodal_model=True,
            hf_config=hf_config,
            multimodal_config=SimpleNamespace(mm_processor_kwargs={}),
        ),
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            num_cpu_blocks=1,
            enable_prefix_caching=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        additional_config={
            "device_group": [0],
            "override_qaic_config": {
                "prefill_seq_len": _PREFILL_SEQ_LEN,
                **(override or {}),
            },
        },
        speculative_config=None,
        kv_transfer_config=None,
        lora_config=None,
    )


def _compile_cfg(vllm_config):
    qaicrt = types.ModuleType("qaicrt")
    qaicrt.QStatus = SimpleNamespace(QS_SUCCESS=0)

    class FakeUtil:
        def getResourceInfo(self, _qid):
            return qaicrt.QStatus.QS_SUCCESS, SimpleNamespace(nspTotal=16)

    qaicrt.Util = FakeUtil

    with (
        patch.dict("sys.modules", {"qaicrt": qaicrt}),
        patch.object(
            qaic_model_loader,
            "QAIC_DEVICE_CONFIG",
            {"default": {}, "target": {}, "draft": {}},
        ),
    ):
        return qaic_model_loader._get_qaic_compile_config(vllm_config, "default").cfg


def test_gemma4_vlm_lang_compile_prefill_spec_matches_runner_chunk():
    modeling_gemma4 = pytest.importorskip(
        "QEfficient.transformers.models.gemma4.modeling_gemma4"
    )
    qeff_cls = modeling_gemma4.QEffGemma4ForConditionalGeneration
    vllm_config = _vlm_vllm_config("gemma4")
    cfg = _compile_cfg(vllm_config)

    hf_config = vllm_config.model_config.hf_config
    fake_model = SimpleNamespace(
        config=SimpleNamespace(vision_config=hf_config.vision_config),
        model=SimpleNamespace(
            language_model=SimpleNamespace(
                config=SimpleNamespace(sliding_window=1024),
                target_layer_ids=None,
            )
        ),
    )
    fake_model._get_mm_tokens_per_image = types.MethodType(
        qeff_cls._get_mm_tokens_per_image, fake_model
    )
    fake_model._get_vision_max_patches = types.MethodType(
        qeff_cls._get_vision_max_patches, fake_model
    )

    # QEff's dual-QPC compile() always forwards enable_chunking (default
    # False), so the class-level target_layer_ids default never applies.
    specializations, _ = qeff_cls.get_specializations(
        fake_model,
        batch_size=1,
        prefill_seq_len=cfg["prefill_seq_len"],
        ctx_len=cfg["ctx_len"],
        img_size=cfg["img_size"],
        kv_offload=True,
        enable_chunking=cfg.get("enable_chunking", False),
        vision_size=cfg["vision_size"],
    )

    prefill_spec = specializations["lang"][0]
    assert prefill_spec["seq_len"] == _PREFILL_SEQ_LEN
    assert prefill_spec["vision_size"] == _PREFILL_SEQ_LEN


def test_gemma4_vlm_lang_compile_enables_chunking():
    cfg = _compile_cfg(_vlm_vllm_config("gemma4"))

    assert cfg["enable_chunking"] is True
    assert cfg["vision_size"] == cfg["prefill_seq_len"] == _PREFILL_SEQ_LEN


def test_gemma4_vlm_enable_chunking_user_override_respected():
    cfg = _compile_cfg(_vlm_vllm_config("gemma4", override={"enable_chunking": False}))

    assert cfg["enable_chunking"] is False


@pytest.mark.parametrize("model_type", ["qwen2_5_vl", "qwen3_vl", "gemma3"])
def test_non_gemma4_vlm_compile_config_unchanged(model_type):
    cfg = _compile_cfg(_vlm_vllm_config(model_type))

    assert "enable_chunking" not in cfg
    assert cfg["vision_size"] == cfg["prefill_seq_len"]


def test_gemma4_vision_only_compile_not_chunked():
    cfg = _compile_cfg(_vlm_vllm_config("gemma4", runner_type="pooling"))

    assert cfg["skip_lang"] is True
    assert "enable_chunking" not in cfg
    assert "vision_size" not in cfg


def test_gemma4_bidirectional_vision_vlm_warns_on_implicit_chunking():
    # 26B-A4B / 31B attend bidirectionally within an image, which is only
    # exact when the whole image is inside one prefill call.
    vllm_config = _vlm_vllm_config("gemma4", bidirectional_attention="vision")

    with patch.object(qaic_model_loader.logger, "warning") as warning:
        cfg = _compile_cfg(vllm_config)

    assert cfg["enable_chunking"] is True
    assert cfg["prefill_seq_len"] == _PREFILL_SEQ_LEN
    warning.assert_called_once()
    assert "use_bidirectional_attention='vision'" in warning.call_args.args[0]


def test_gemma4_bidirectional_vision_vlm_explicit_chunking_opt_in():
    vllm_config = _vlm_vllm_config(
        "gemma4", override={"enable_chunking": True}, bidirectional_attention="vision"
    )

    with patch.object(qaic_model_loader.logger, "warning") as warning:
        cfg = _compile_cfg(vllm_config)

    assert cfg["enable_chunking"] is True
    warning.assert_not_called()


def test_gemma4_vlm_without_bidirectional_vision_does_not_warn():
    with patch.object(qaic_model_loader.logger, "warning") as warning:
        _compile_cfg(_vlm_vllm_config("gemma4"))

    warning.assert_not_called()


def test_gemma4_bidirectional_vision_only_compile_allowed():
    vllm_config = _vlm_vllm_config(
        "gemma4", runner_type="pooling", bidirectional_attention="vision"
    )

    assert "enable_chunking" not in _compile_cfg(vllm_config)
