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

Also hand ``EngineArgs.additional_config`` to the platform before
``ModelConfig`` resolves ``dtype="auto"`` from
``current_platform.supported_dtypes``, which depends on the AIC hardware
version of the target device (``device_group`` in AoT mode).

For a disagg prefill instance (``kv_producer``), default ``max_num_seqs`` to 1
and ``max_num_batched_tokens`` to ``max_model_len`` when the user leaves them
unset, so one sync prefill step carries a whole prompt.
"""

from vllm.engine.arg_utils import EngineArgs
from vllm_qaic.logger import init_logger
from vllm_qaic.platform import QaicPlatform

logger = init_logger(__name__)

_DEFAULTS_METHOD = "_set_default_chunked_prefill_and_prefix_caching_args"
_PATCHED_ATTR = "_qaic_prefix_caching_default_patch_applied"
_MODEL_CONFIG_PATCHED_ATTR = "_qaic_create_model_config_patch_applied"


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


def _patch_create_model_config() -> None:
    if getattr(EngineArgs, _MODEL_CONFIG_PATCHED_ATTR, False):
        return

    original = EngineArgs.create_model_config

    def _qaic_create_model_config(self):
        # The platform otherwise only sees additional_config later, in
        # check_and_update_config, after the dtype is already fixed.
        QaicPlatform.set_engine_additional_config(self.additional_config)
        model_config = original(self)
        if getattr(self.kv_transfer_config, "kv_role", None) == "kv_producer":
            # max_num_seqs is the prefill KV slot count and must be <= stages
            # with async scheduling; vLLM's default of 256 fails that check.
            if self.max_num_seqs is None:
                self.max_num_seqs = 1
            # A sync prefill step drains the pipeline before the next one, so
            # let one step carry the whole prompt unless the user set a budget.
            if self.max_num_batched_tokens is None:
                self.max_num_batched_tokens = model_config.max_model_len
        return model_config

    EngineArgs.create_model_config = _qaic_create_model_config
    setattr(EngineArgs, _MODEL_CONFIG_PATCHED_ATTR, True)


_patch_prefix_caching_default()
_patch_create_model_config()
