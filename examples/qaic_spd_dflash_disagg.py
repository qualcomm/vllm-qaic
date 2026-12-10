# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Non-streaming DFlash/DFlash2 disaggregation for text and vision-language models.

Requires qaic_disagg with speculative decoding support. Supported targets build
draft prompt KV in the target prefill graph by default. Use --no-dflash-context-kv
to transfer prompt features and run DLM prefill on the decode side instead.
DFlash2 uses argmax drafting, without candidate-selector rescoring.
Omit QPC paths to use QEfficient's compile cache or compile missing configurations.
Additional arguments are forwarded to the existing qaic_disagg launcher.
"""

import argparse
import json
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--draft-model", default="z-lab/Qwen3-8B-DFlash-b16")
    parser.add_argument(
        "--dflash-context-kv",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Compute draft prompt KV in the target prefill QPC "
            "(default for supported targets)."
        ),
    )
    parser.add_argument("--prefill-devices", default="0,1,2,3")
    parser.add_argument("--decode-devices", default="4,5,6,7")
    parser.add_argument("--dlm-devices", default="8,9,10,11")
    parser.add_argument("--vision-devices")
    parser.add_argument("--vision-qpc")
    parser.add_argument("--vision-port", type=int, default=8003)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--prefill-qpc")
    parser.add_argument("--decode-qpc")
    parser.add_argument("--dlm-qpc")
    parser.add_argument("--prefill-port", type=int, default=8001)
    parser.add_argument("--decode-port", type=int, default=8002)
    parser.add_argument("--ctx-len", type=int, default=4096)
    parser.add_argument("--prefill-seq-len", type=int, default=128)
    parser.add_argument("--prefill-max-num-seqs", type=int, default=1)
    parser.add_argument("--decode-max-num-seqs", type=int, default=1)
    parser.add_argument("--prefill-pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--cores", type=int, default=8)
    parser.add_argument("--tlm-cores", type=int)
    parser.add_argument("--dlm-cores", type=int)
    parser.add_argument("--vision-cores", type=int)
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument(
        "--enable-thinking",
        action="store_true",
        default=None,
        help="Override thinking (Qwen3.5-family default: DFlash on, DFlash2 off).",
    )
    thinking.add_argument(
        "--disable-thinking",
        "--no-enable-thinking",
        dest="enable_thinking",
        action="store_false",
    )
    parser.add_argument(
        "--mxfp6-matmul", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--mxint8-kv-cache", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--prefill-mxint8-mdp-io",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Producer inter-device compression override; existing QPCs must match.",
    )
    parser.add_argument("--aic-enable-depth-first", action="store_true")
    args, launcher_args = parser.parse_known_args()

    from transformers import AutoConfig

    target = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    config = AutoConfig.from_pretrained(args.draft_model, trust_remote_code=True)
    is_dflash2 = "DFlash2DraftModel" in (getattr(config, "architectures", None) or [])
    supports_context_kv = target.model_type in {
        "qwen3",
        "llama",
        "qwen3_5",
        "qwen3_5_moe",
    }
    if args.dflash_context_kv is None:
        args.dflash_context_kv = supports_context_kv
    if args.dflash_context_kv and not supports_context_kv:
        parser.error(
            "Context-KV requires DFlash/DFlash2 with a Qwen3, Llama, "
            "or Qwen3.5 dense/MoE target."
        )
    if args.enable_thinking is None:
        args.enable_thinking = (
            target.model_type in {"qwen3_5", "qwen3_5_moe"} and not is_dflash2
        )
    block_size = (
        getattr(config, "block_size", None) or config.dflash_config["block_size"]
    )
    if args.prefill_seq_len < block_size or args.prefill_seq_len % block_size:
        parser.error("Prefill length must be a positive block_size multiple.")
    if args.decode_qpc and not args.dlm_qpc:
        parser.error("Pass --dlm-qpc with --decode-qpc, or omit both to compile.")
    if args.vision_qpc and not args.vision_devices:
        parser.error("--vision-qpc requires --vision-devices.")
    if args.vision_devices and getattr(target, "vision_config", None) is None:
        parser.error("--vision-devices requires a vision-language target.")
    groups = [
        [int(d) for d in group.split(",")]
        for group in (args.prefill_devices, args.decode_devices, args.dlm_devices)
    ]
    devices = [device for group in groups for device in group]
    if args.vision_devices:
        devices.extend(int(device) for device in args.vision_devices.split(","))
    if len(set(devices)) != len(devices):
        parser.error("Prefill, decode, DLM, and vision device groups must not overlap.")

    common = {
        "num_cores": args.cores,
        "mxfp6_matmul": args.mxfp6_matmul,
        "mxint8_kv_cache": args.mxint8_kv_cache,
        "aic_enable_depth_first": args.aic_enable_depth_first,
        "mos": 1,
    }
    prefill, decode, draft = (dict(common) for _ in range(3))
    if args.prefill_mxint8_mdp_io is None and args.dflash_context_kv:
        args.prefill_mxint8_mdp_io = False
    if args.prefill_mxint8_mdp_io is not None:
        prefill["allow_mxint8_mdp_io"] = args.prefill_mxint8_mdp_io
    for cfg in (prefill, decode):
        cfg["num_cores"] = args.tlm_cores or args.cores
    draft["num_cores"] = args.dlm_cores or args.cores
    if getattr(target, "vision_config", None) is not None:
        for cfg, bs in (
            (prefill, args.prefill_max_num_seqs),
            (decode, args.decode_max_num_seqs),
        ):
            cfg.update(skip_vision=True, height=args.image_size, width=args.image_size)
            if target.model_type in {"qwen3_5", "qwen3_5_moe"} and bs == 1:
                cfg["pretrained_extra_args"] = {"continuous_batching": False}
    for cfg in (prefill, decode):
        cfg["prefill_seq_len"] = args.prefill_seq_len
    if args.prefill_pipeline_parallel_size > 1:
        prefill["mdp_strategy"] = "intersection"
    for cfg, path in (
        (prefill, args.prefill_qpc),
        (decode, args.decode_qpc),
        (draft, args.dlm_qpc),
    ):
        if path:
            cfg["qpc_path"] = path
    draft.update(device_group=groups[2], prefill_seq_len=block_size)
    if args.dflash_context_kv:
        for cfg in (prefill, decode):
            cfg["qaic_config"] = {"dflash_context_kv": True}
        draft["qaic_config"] = {"dflash_target_seq_len": block_size}
    speculative = {
        "method": "dflash",
        "model": args.draft_model,
        "num_speculative_tokens": block_size - 1,
    }
    tokens_per_request = args.prefill_seq_len + block_size
    max_batch = max(args.prefill_max_num_seqs, args.decode_max_num_seqs)
    options = {
        "model": args.model,
        "prefill-port": args.prefill_port,
        "decode-port": args.decode_port,
        "prefill-device-group": args.prefill_devices,
        "decode-device-group": args.decode_devices,
        "prefill-max-num-seqs": args.prefill_max_num_seqs,
        "decode-max-num-seqs": args.decode_max_num_seqs,
        "prefill-pipeline-parallel-size": args.prefill_pipeline_parallel_size,
        "max-model-len": args.ctx_len,
        "prefill-max-num-batched-tokens": args.prefill_max_num_seqs
        * tokens_per_request,
        "max-num-batched-tokens": max_batch * tokens_per_request,
        "quantization": "mxfp6" if args.mxfp6_matmul else None,
        "kv-cache-dtype": "mxint8" if args.mxint8_kv_cache else "auto",
        "prefill-override-qaic-config": json.dumps(prefill),
        "decode-override-qaic-config": json.dumps(decode),
        # Prefill exports prompt state; only decode loads the full draft model.
        "speculative-config": json.dumps(speculative),
        "decode-speculative-config": json.dumps(
            {**speculative, "draft_override_qaic_config": draft}
        ),
    }
    if args.vision_devices:
        vision = dict(
            common,
            num_cores=args.vision_cores or args.cores,
            height=args.image_size,
            width=args.image_size,
        )
        if args.vision_qpc:
            vision["qpc_path"] = args.vision_qpc
        options.update(
            {
                "encode-device-group": args.vision_devices,
                "encode-port": args.vision_port,
                "encode-max-num-seqs": 1,
                "encode-override-qaic-config": json.dumps(vision),
                "limit-mm-per-prompt": json.dumps({"image": 1, "video": 0}),
                "mm-processor-kwargs": json.dumps(
                    {"min_pixels": args.image_size**2, "max_pixels": args.image_size**2}
                ),
            }
        )
    if target.model_type in {"qwen3_5", "qwen3_5_moe"}:
        options["default-chat-template-kwargs"] = json.dumps(
            {"enable_thinking": args.enable_thinking}
        )
    command = [sys.executable, "-m", "qaic_disagg"]
    for name, value in options.items():
        if value is not None:
            command.extend((f"--{name}", str(value)))
    command += ["--no-async-scheduling", "--no-enable-prefix-caching", *launcher_args]
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
