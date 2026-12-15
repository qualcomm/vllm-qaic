# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

"""CPU tests for the QAIC prefix-caching default patch."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

import vllm_qaic.patch  # noqa: F401  # applies patch_engine_args
from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser


def _model_config(prefix_caching_supported=True, runner_type="generate"):
    return SimpleNamespace(
        is_chunked_prefill_supported=True,
        is_prefix_caching_supported=prefix_caching_supported,
        runner_type=runner_type,
    )


def _resolve(engine_args, model_config=None):
    engine_args._set_default_chunked_prefill_and_prefix_caching_args(
        model_config or _model_config()
    )
    return engine_args.enable_prefix_caching


@pytest.mark.parametrize("cls", [EngineArgs, AsyncEngineArgs])
def test_unset_defaults_to_false(cls):
    assert _resolve(cls(model="dummy")) is False


@pytest.mark.parametrize("value", [True, False])
def test_explicit_value_is_kept(value):
    assert _resolve(EngineArgs(model="dummy", enable_prefix_caching=value)) is value


def test_explicit_true_kept_when_model_does_not_support_it():
    # Upstream only warns here; the patch must not override an explicit value.
    model_config = _model_config(prefix_caching_supported=False, runner_type="pooling")
    engine_args = EngineArgs(model="dummy", enable_prefix_caching=True)
    assert _resolve(engine_args, model_config) is True


@pytest.mark.parametrize(
    "argv, expected",
    [
        ([], False),
        (["--enable-prefix-caching"], True),
        (["--no-enable-prefix-caching"], False),
    ],
)
def test_cli(argv, expected):
    # AsyncEngineArgs.add_cli_args calls pre_register_and_update(parser).
    parser = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(argv)
    engine_args = AsyncEngineArgs.from_cli_args(args)
    assert _resolve(engine_args) is expected


def test_pre_register_and_update_applies_patch():
    # LLM()/EngineArgs reach the plugin only through the parser-less
    # pre_register_and_update() call at the top of create_engine_config, so
    # check in a fresh interpreter that this call alone installs the patch.
    code = (
        "from vllm.engine.arg_utils import EngineArgs\n"
        "from vllm.platforms import current_platform\n"
        "assert not hasattr(EngineArgs, '_qaic_prefix_caching_default_patch_applied')\n"
        "current_platform.pre_register_and_update()\n"
        "assert EngineArgs._qaic_prefix_caching_default_patch_applied\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
