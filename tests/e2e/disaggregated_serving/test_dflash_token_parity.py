# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Compare real output token IDs from base and disaggregated DFlash on QAIC."""

from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
import requests
from transformers import AutoTokenizer

from .fixtures import _free_ports

MODEL = "Qwen/Qwen3-4B"
DRAFT_MODEL = "z-lab/Qwen3-4B-DFlash-b16"
PREFILL_LEN = 128
CTX_LEN = 512
OUTPUT_LEN = 128


@contextmanager
def _running_server(command, port, log_path, timeout=3600):
    """Keep startup failures and teardown confined to this test's process group."""
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=log_path.parent,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    pytest.fail(f"Server exited with {process.returncode}: {log_path}")
                try:
                    response = requests.get(
                        f"http://127.0.0.1:{port}/v1/models", timeout=2
                    )
                    if response.status_code == 200:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                pytest.fail(f"Server startup timed out: {log_path}")
            yield
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=180)
            except subprocess.TimeoutExpired:
                pass
            finally:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=30)


def _server_commands(device_groups, ports):
    prefill_devices, decode_devices, draft_devices = device_groups
    port, prefill_port, decode_port, kv_port = ports
    override = {
        "num_cores": 8,
        "prefill_seq_len": PREFILL_LEN,
        "mxfp6_matmul": False,
        "mxint8_kv_cache": False,
        "allow_mxint8_mdp_io": False,
        "aic_enable_depth_first": True,
    }
    common = [
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--seed",
        "0",
        "--served-model-name",
        MODEL,
    ]
    base = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL,
        "--max-model-len",
        str(CTX_LEN),
        "--max-num-seqs",
        "1",
        "--max-num-batched-tokens",
        str(PREFILL_LEN),
        "--kv-cache-dtype",
        "auto",
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--additional-config",
        json.dumps({"device_group": decode_devices, "override_qaic_config": override}),
        *common,
    ]
    example = Path(__file__).resolve().parents[3] / "examples/qaic_spd_dflash_disagg.py"
    disagg = [
        sys.executable,
        str(example),
        "--model",
        MODEL,
        "--draft-model",
        DRAFT_MODEL,
        "--prefill-devices",
        ",".join(map(str, prefill_devices)),
        "--decode-devices",
        ",".join(map(str, decode_devices)),
        "--dlm-devices",
        ",".join(map(str, draft_devices)),
        "--prefill-port",
        str(prefill_port),
        "--decode-port",
        str(decode_port),
        "--kv-handOff-port",
        str(kv_port),
        "--kv-store-size",
        "4",
        "--proxy-workers",
        "1",
        "--ctx-len",
        str(CTX_LEN),
        "--prefill-seq-len",
        str(PREFILL_LEN),
        "--no-mxfp6-matmul",
        "--no-mxint8-kv-cache",
        "--prefill-override-qaic-config",
        json.dumps(override),
        "--decode-override-qaic-config",
        json.dumps(override),
        *common,
    ]
    return {"base": base, "dflash_disagg": disagg}


@pytest.mark.qaic_disagg_installed
@pytest.mark.qaic_aot_mode
@pytest.mark.qaic_test_config(num_device_groups=3, device_group_size=4)
def test_dflash_disagg_matches_base_greedy(device_groups, tmp_path):
    """Exercise short, boundary, and multi-chunk prompts using FP16 graphs."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    text = "Explain how a computer stores numbers and performs arithmetic. " * 64
    tokens = tokenizer.encode(text, add_special_tokens=False)
    lengths = (16, PREFILL_LEN - 1, PREFILL_LEN, 2 * PREFILL_LEN + 1)
    assert len(tokens) >= max(lengths)
    prompts = [tokens[:length] for length in lengths]
    ports = _free_ports("127.0.0.1", 4)
    outputs = {}
    for mode, command in _server_commands(device_groups, ports).items():
        with _running_server(command, ports[0], tmp_path / f"{mode}.log"):
            outputs[mode] = []
            for prompt in prompts:
                response = requests.post(
                    f"http://127.0.0.1:{ports[0]}/v1/completions",
                    json={
                        "model": MODEL,
                        "prompt": prompt,
                        "temperature": 0,
                        "seed": 0,
                        "max_tokens": OUTPUT_LEN,
                        "ignore_eos": True,
                        "return_token_ids": True,
                    },
                    timeout=300,
                )
                response.raise_for_status()
                data = response.json()
                assert len(data["choices"]) == 1
                choice = data["choices"][0]
                ids = choice.get("token_ids")
                assert ids is not None, "Server must return IDs, not retokenized text"
                assert len(ids) == OUTPUT_LEN
                assert data["usage"]["prompt_tokens"] == len(prompt)
                outputs[mode].append(ids)
        (tmp_path / "token_ids.json").write_text(json.dumps(outputs, indent=2))
    for length, base, disagg in zip(
        lengths, outputs["base"], outputs["dflash_disagg"], strict=True
    ):
        assert base == disagg, (
            f"Generated token IDs differ for prompt length {length}:\n"
            f"base={base}\ndflash_disagg={disagg}"
        )
