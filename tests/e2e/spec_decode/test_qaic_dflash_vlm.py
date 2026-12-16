# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Pretrained QAIC DFlash vs vanilla greedy parity, including 256-token output,
at max_num_seqs 1 and 2, with a mean draft-acceptance floor.

Requires checkpoints, a compiler and eight free QAIC devices. Qwen3-VL also
requires VLLM_QAIC_QWEN3_VL_DRAFT to point to its local draft checkpoint.
The default unquantized comparison deliberately requires exact token equality;
matching compiler settings alone does not guarantee numerical equivalence.
"""

import copy
import os

import pytest
from PIL import Image, ImageDraw
from transformers import AutoProcessor
from vllm import SamplingParams

# Floor on the mean number of accepted draft tokens per drafting step,
# vllm:spec_decode_num_accepted_tokens / vllm:spec_decode_num_drafts, summed over
# every generate() call of the speculative engine (mean acceptance length is this
# plus the bonus token). Why 1.0:
# - No QAIC device run of these VLM rows has recorded an acceptance rate yet, and
#   the text DFlash tests (test_qaic_dflash.py) assert parity only, with no floor,
#   so there is no in-repo known-good value to derive a tighter bound from.
# - z-lab reports greedy DFlash acceptance lengths of roughly 4-7 tokens per step
#   at block size 16 (3-6 accepted drafts plus the bonus token). 1.0 is several
#   times below that, which leaves room for the synthetic, repetitive prompt, the
#   image prompt and per-family draft quality.
# - A misaligned draft (DLM positions or KV one slot off, the symptom of review
#   comments 7 and 8) stays lossless but accepts almost nothing: the mean drops
#   toward 0. The previous `count > 0` check passed with a single accepted token
#   anywhere in the run; this floor fails that case.
# Tighten per model once a device run records real values; the failure message
# reports the measured mean.
_MIN_MEAN_ACCEPTED_PER_DRAFT = 1.0


@pytest.fixture(scope="module", autouse=True)
def _spawn_engine_core():
    """Each row builds several LLMs in one process, and between them the
    frontend runs torch CPU ops (the Qwen image processor), which start its
    OpenMP pool. A forked EngineCore inherits that pool's state without its
    threads and deadlocks in its first parallel op (`CpuGpuBuffer`'s
    `torch.zeros`), so spawn it instead. Spawning also keeps the frontend's
    QAIC handle out of the EngineCore, as in test_qaic_dflash.py."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        yield


# The vanilla Gemma4 reference fails engine init, before DFlash runs. Without
# target_layer_ids QEfficient compiles Gemma4 with enable_chunking=False and
# prefill_seq_len + mm_tokens_per_image (128 + 280 = 408, modeling_gemma4.py),
# while vllm-qaic chunks prefill at 128, so the first warmup prefill finds no
# matching specialization. This is a main bug outside the DFlash path; the
# DFlash target enables chunking and is unaffected. Drop the mark once vanilla
# Gemma4 VLM chunked prefill is fixed.
_VANILLA_GEMMA4_CHUNKING = pytest.mark.xfail(
    strict=True,
    raises=RuntimeError,
    reason="vanilla Gemma4 VLM compiles prefill at 128 + 280 tokens but runs "
    "128-token chunks (main bug)",
)


def _row(target, draft, max_num_seqs=1):
    # bs=1 rows keep their pre-existing test IDs.
    suffix = "" if max_num_seqs == 1 else f"-bs{max_num_seqs}"
    marks = [_VANILLA_GEMMA4_CHUNKING] if target.startswith("google/gemma-4") else []
    return pytest.param(
        target, draft, max_num_seqs, id=f"{target}-{draft}{suffix}", marks=marks
    )


def _spec_counter(llm, name):
    return sum(metric.value for metric in llm.get_metrics() if metric.name == name)


@pytest.mark.qaic_aot_mode
@pytest.mark.qaic_test_config(num_device_groups=2, device_group_size=4)
@pytest.mark.parametrize(
    "target,draft,max_num_seqs",
    [
        _row("Qwen/Qwen3.5-4B", "z-lab/Qwen3.5-4B-DFlash"),
        _row("Qwen/Qwen3.6-35B-A3B", "z-lab/Qwen3.6-35B-A3B-DFlash"),
        _row("google/gemma-4-31B-it", "z-lab/gemma-4-31B-it-DFlash"),
        _row("google/gemma-4-26B-A4B-it", "z-lab/gemma-4-26B-A4B-it-DFlash"),
        _row("Qwen/Qwen3-VL-32B-Instruct", None),
        # Batch > 1 (review U2): concurrent decode rows at different positions
        # plus mixed decode/prefill steps, on an mrope target (comment 7, padded
        # mrope layout) and a non-mrope Gemma4 target (comment 8, DLM
        # alignment). The exact triggers (a decode row scheduled with fewer than
        # active_k + 1 tokens; the gate closing on a prefill-completion step) are
        # not reachable on demand here and stay covered by
        # tests/unit/spec_decode/test_dflash_{decode_padding,kv_advance}.py.
        _row("Qwen/Qwen3.5-4B", "z-lab/Qwen3.5-4B-DFlash", max_num_seqs=2),
        _row(
            "google/gemma-4-26B-A4B-it",
            "z-lab/gemma-4-26B-A4B-it-DFlash",
            max_num_seqs=2,
        ),
    ],
)
def test_dflash_vlm_matches_vanilla(
    vllm_runner, device_groups, target, draft, max_num_seqs
):
    if draft is None:
        draft = os.environ.get("VLLM_QAIC_QWEN3_VL_DRAFT")
        if not draft:
            pytest.fail("Set VLLM_QAIC_QWEN3_VL_DRAFT to the local Qwen3-VL draft")
    is_qwen = target.startswith("Qwen/")
    processor = AutoProcessor.from_pretrained(target, trust_remote_code=True)
    processor_kwargs = {"min_pixels": 448**2, "max_pixels": 448**2} if is_qwen else {}
    compile_config = {
        "num_cores": 8,
        "prefill_seq_len": 128,
        "mxfp6_matmul": False,
        "mxint8_kv_cache": False,
        "aic_enable_depth_first": False,
        **({"height": 448, "width": 448} if is_qwen else {}),
    }
    common = dict(
        max_num_seqs=max_num_seqs,
        max_model_len=4096,
        async_scheduling=False,
        enable_prefix_caching=False,
        quantization=None,
        kv_cache_dtype="auto",
        seed=0,
        disable_log_stats=False,
        enable_mm_embeds=True,
        limit_mm_per_prompt={"image": 1, "video": 0},
        mm_processor_kwargs=processor_kwargs,
        long_prefill_token_threshold=128,
    )
    image = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((32, 32, 200, 200), fill="red")
    draw.ellipse((240, 240, 410, 410), fill="blue")
    question = "Describe the shapes and colors, then explain how to draw them. "
    detail = "Give a detailed step-by-step explanation with concrete examples. "
    # (has_image, detail repeats, max_tokens divisor). Request 1 carries the image.
    request_specs = [(False, 24, 1), (True, 24, 1)]
    if max_num_seqs > 1:
        # Three prompt lengths: short text < long text < long text + image. The
        # image request stops at half length, so the third request (in either
        # order) prefills while the first is still decoding.
        request_specs = [(False, 24, 1), (True, 24, 2), (False, 14, 1)]
    requests = []
    for with_image, repeats, _ in request_specs:
        content = ([{"type": "image"}] if with_image else []) + [
            {"type": "text", "text": question + detail * repeats}
        ]
        requests.append(
            {
                "prompt": processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            }
        )
    # Encode once and give both language runs identical image embeddings.
    # The vision encoder runs one image prompt; keep it at bs=1 so the bs=2 rows
    # reuse the bs=1 encoder compile.
    with vllm_runner(
        target,
        runner="pooling",
        **{**common, "max_num_seqs": 1},
        additional_config={
            "override_qaic_config": {
                **compile_config,
                "device_group": device_groups[0],
            }
        },
    ) as vision:
        embeddings = vision.llm.encode(
            [
                {
                    "prompt": requests[1]["prompt"],
                    "multi_modal_data": {"image": image},
                }
            ],
            pooling_task="embed",
        )[0].outputs.data
    if is_qwen:
        grid = processor(
            text=requests[1]["prompt"],
            images=image,
            return_tensors="pt",
            **processor_kwargs,
        )["image_grid_thw"]
        embeddings = {"image_embeds": embeddings, "image_grid_thw": grid}
    requests[1]["multi_modal_data"] = {"image": embeddings}
    results = []
    for speculative in (False, True):
        additional = {
            "override_qaic_config": {
                **compile_config,
                "device_group": device_groups[0],
            }
        }
        if speculative:
            additional["draft_override_qaic_config"] = {
                "device_group": device_groups[1],
                "num_cores": 8,
                "prefill_seq_len": 16,
                "mxfp6_matmul": False,
                "mxint8_kv_cache": False,
                "aic_enable_depth_first": False,
            }
        with vllm_runner(
            target,
            **common,
            enable_chunked_prefill=True,
            additional_config=additional,
            speculative_config={
                "method": "dflash",
                "model": draft,
                "num_speculative_tokens": 15,
            }
            if speculative
            else None,
        ) as runner:
            runs = []
            for length in (32, 256):
                max_tokens = [length // divisor for *_, divisor in request_specs]
                params = [
                    SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
                    for n in max_tokens
                ]
                for order in (slice(None), slice(None, None, -1)):
                    output = runner.llm.generate(
                        copy.deepcopy(requests[order]), params[order]
                    )
                    assert len(output) == len(requests)
                    ids = [list(item.outputs[0].token_ids) for item in output]
                    assert [len(tokens) for tokens in ids] == max_tokens[order]
                    assert all(len(item.prompt_token_ids) > 128 for item in output)
                    runs.append(ids)
            if speculative:
                drafts = _spec_counter(runner.llm, "vllm:spec_decode_num_drafts")
                accepted = _spec_counter(
                    runner.llm, "vllm:spec_decode_num_accepted_tokens"
                )
                assert drafts > 0, "DFlash never proposed a draft"
                mean_accepted = accepted / drafts
                assert mean_accepted >= _MIN_MEAN_ACCEPTED_PER_DRAFT, (
                    f"{target} (max_num_seqs={max_num_seqs}): mean accepted draft "
                    f"tokens per step {mean_accepted:.2f} ({accepted:.0f}/"
                    f"{drafts:.0f}) is below {_MIN_MEAN_ACCEPTED_PER_DRAFT}"
                )
            results.append(runs)
    for run, (base, spec) in enumerate(zip(*results, strict=True)):
        for request, (expected, actual) in enumerate(zip(base, spec, strict=True)):
            assert actual == expected, (
                f"{target}: run {run}, request {request} diverged"
            )
    for runs in results:
        assert runs[0] == runs[1][::-1]
        assert runs[2] == runs[3][::-1]
