# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------
"""Isolated regressions for the optional Cohere processor dependency."""

from multiprocessing.reduction import ForkingPickler
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize("model_type", ["whisper", "qwen2_5_vl", "gemma3", "gemma4"])
def test_non_cohere_registration_does_not_import_torchaudio(model_type):
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys
        from unittest.mock import Mock

        import vllm

        original_find_spec = importlib.util.find_spec

        def find_spec(name, *args, **kwargs):
            if name == "torchaudio" or name.startswith("torchaudio."):
                return None
            return original_find_spec(name, *args, **kwargs)

        importlib.util.find_spec = find_spec

        class NoTorchaudio(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torchaudio" or fullname.startswith("torchaudio."):
                    raise ModuleNotFoundError("torchaudio deliberately unavailable",
                                              name=fullname)

        sys.meta_path.insert(0, NoTorchaudio())
        import vllm_qaic.model_loader.qaic_custom_mm_processor as processors

        register = Mock(return_value=Mock())
        processors.MULTIMODAL_REGISTRY.register_processor = register
        processors.register_qaic_custom_mm_processor(sys.argv[1])
        expected_calls = {"whisper": 0, "qwen2_5_vl": 1, "gemma3": 1, "gemma4": 2}
        assert register.call_count == expected_calls[sys.argv[1]]
        assert "vllm.model_executor.models.cohere_asr" not in sys.modules
        assert "vllm.transformers_utils.processors.cohere_asr" not in sys.modules
        assert ("transformers.models.cohere_asr.feature_extraction_cohere_asr"
                not in sys.modules)
        assert "torchaudio" not in sys.modules
        try:
            processors.register_qaic_custom_mm_processor("cohere_asr")
        except ModuleNotFoundError as error:
            assert error.name == "torchaudio"
        else:
            raise AssertionError("Cohere must load its actual optional dependency")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, model_type],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_lazy_cohere_classes_are_cached_and_serializable_in_fresh_process():
    pytest.importorskip("torchaudio")
    import vllm_qaic.model_loader.qaic_custom_mm_processor as processors

    classes = (
        processors.QaicCohereASRFeatureExtractor,
        processors.QaicCohereASRProcessor,
        processors.QaicCohereASRProcessingInfo,
        processors.QaicCohereASRMultiModalProcessor,
        processors.QaicCohereASRDummyInputsBuilder,
    )
    for cls in classes:
        assert cls.__module__ == processors.__name__
        assert cls.__qualname__ == cls.__name__
        assert getattr(processors, cls.__name__) is cls
        assert ForkingPickler.loads(ForkingPickler.dumps(cls)) is cls

    script = textwrap.dedent(
        """
        from multiprocessing.reduction import ForkingPickler
        import sys
        import vllm
        import vllm_qaic.model_loader.qaic_custom_mm_processor as processors

        assert "vllm.model_executor.models.cohere_asr" not in sys.modules
        classes = ForkingPickler.loads(bytes.fromhex(sys.argv[1]))
        for cls in classes:
            assert getattr(processors, cls.__name__) is cls
            assert cls.__qualname__ == cls.__name__
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, ForkingPickler.dumps(classes).hex()],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
