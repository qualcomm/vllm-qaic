# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

"""Default prefix caching to off on QAIC unless the user enables it.

Upstream resolves ``EngineArgs.enable_prefix_caching=None`` to
``model_config.is_prefix_caching_supported`` (True for decoder models) inside
``EngineArgs.create_engine_config``. A parser default only reaches the CLI
entry points that call ``QaicPlatform.pre_register_and_update(parser)``, so
``LLM(...)`` and direct ``EngineArgs(...)`` would still enable it.
"""

from vllm.engine.arg_utils import EngineArgs
from vllm_qaic.logger import init_logger

logger = init_logger(__name__)

_DEFAULTS_METHOD = "_set_default_chunked_prefill_and_prefix_caching_args"
_PATCHED_ATTR = "_qaic_prefix_caching_default_patch_applied"


def _patch_prefix_caching_default() -> None:
    # Fail loudly if upstream renames the hook, rather than silently letting
    # prefix caching fall back to upstream's default of enabled.
    assert hasattr(EngineArgs, _DEFAULTS_METHOD), (
        f"EngineArgs.{_DEFAULTS_METHOD} not found; update {__name__} for "
        "this vLLM version"
    )
    if getattr(EngineArgs, _PATCHED_ATTR, False):
        return

    original = getattr(EngineArgs, _DEFAULTS_METHOD)

    def _qaic_set_default_chunked_prefill_and_prefix_caching_args(
        self, model_config
    ) -> None:
        if self.enable_prefix_caching is None:
            self.enable_prefix_caching = False
            logger.info_once(
                "Prefix caching is disabled by default on QAIC; pass "
                "enable_prefix_caching=True or --enable-prefix-caching "
                "to enable it."
            )
        original(self, model_config)

    setattr(
        EngineArgs,
        _DEFAULTS_METHOD,
        _qaic_set_default_chunked_prefill_and_prefix_caching_args,
    )
    setattr(EngineArgs, _PATCHED_ATTR, True)


_patch_prefix_caching_default()
