# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Hardware regression for vanilla Gemma4 VLM chunked prefill (AOT).

Gemma4 expands one image into ``mm_tokens_per_image`` (280) placeholder
tokens. Without ``enable_chunking`` QEfficient compiles the language prefill
specialization at ``prefill_seq_len + 280`` tokens while the QAIC runner
submits ``prefill_seq_len``-token chunks, so the first prefill finds no
matching specialization. These tests run an image prompt whose 280 image
tokens straddle two 128-token chunk boundaries and check that the model both
runs and actually reads the image.

``google/gemma-4-E2B-it`` is the smallest Gemma4 checkpoint and does not use
bidirectional vision attention (``use_bidirectional_attention`` is unset), so
splitting the image across prefill chunks is numerically exact for it.
"""

import pytest
from PIL import Image

from vllm import SamplingParams

from .conftest import encode_if_mm

_MODEL = "google/gemma-4-E2B-it"
_PREFILL_SEQ_LEN = 128
_COLOR_QUESTION = (
    "What is the color of this image? Answer with a single lowercase word."
)
# Pure, saturated fills keep the oracle independent of a reference run: a
# model that sees the pixels names the color, one that sees zero or misplaced
# vision embeddings cannot.
_COLORS = {"red": (255, 0, 0), "blue": (0, 0, 255), "green": (0, 255, 0)}
_QAIC_CONFIG = {"use_onnx_subfunctions": False, "split_model_io": True}


def _prompt(question: str, with_image: bool) -> str:
    placeholder = "<|image|>" if with_image else ""
    return f"<bos><|turn>user\n{placeholder}{question}<turn|>\n<|turn>model\n"


def _solid_image(rgb: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", (448, 448), rgb)


@pytest.mark.qaic_aot_mode("Gemma4 prefill specializations are an AOT compile issue")
@pytest.mark.qaic_test_config(
    model_name=_MODEL,
    seq_len=_PREFILL_SEQ_LEN,
    ctx_len=2048,
    decode_bsz=1,
    num_device_groups=2,
    device_group_size=1,
)
def test_gemma4_chunked_prefill_image_and_text(make_runner, device_groups):
    """Dual-QPC flow: the vision-encoder QPC embeds each image, and the
    language QPC prefills the 280 image tokens across 128-token chunks. A
    text-only prompt runs through the same language QPC as a control."""
    sampling_params = SamplingParams(temperature=0.0, max_tokens=8)
    image_inputs = [
        {
            "prompt": _prompt(_COLOR_QUESTION, with_image=True),
            "multi_modal_data": {"image": _solid_image(rgb)},
        }
        for rgb in _COLORS.values()
    ]
    text_prompt = _prompt("What is 2 + 3? Answer with only the number.", False)

    with (
        make_runner(
            async_scheduling=False,
            dg=device_groups[0],
            max_num_seqs=1,
            runner="pooling",
            quantization=None,
            kv_cache_dtype="auto",
            override_qaic_config=dict(_QAIC_CONFIG),
            limit_mm_per_prompt={"image": 1},
        ) as vision_runner,
        make_runner(
            async_scheduling=False,
            dg=device_groups[1],
            max_num_seqs=1,
            enable_chunked_prefill=True,
            quantization=None,
            kv_cache_dtype="auto",
            override_qaic_config=dict(_QAIC_CONFIG),
            enable_mm_embeds=True,
            limit_mm_per_prompt={"image": 1},
        ) as lang_runner,
    ):
        gen_inputs = encode_if_mm(vision_runner, image_inputs, _MODEL)
        image_outputs = lang_runner.llm.generate(gen_inputs, sampling_params)
        text_outputs = lang_runner.llm.generate([text_prompt], sampling_params)

    assert len(image_outputs) == len(_COLORS)
    for color, output in zip(_COLORS, image_outputs, strict=True):
        # The image span must cross chunk boundaries, otherwise this test does
        # not exercise chunked multimodal prefill.
        assert len(output.prompt_token_ids) > 2 * _PREFILL_SEQ_LEN
        text = output.outputs[0].text.strip().lower()
        assert color in text, f"expected {color!r} for a {color} image, got {text!r}"

    assert "5" in text_outputs[0].outputs[0].text
