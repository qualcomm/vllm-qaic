# ------------------------------------------------------------------
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear
# ------------------------------------------------------------------

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
)


class _NoKwargsConnector:
    def bind_connector_metadata(self, metadata):
        self.metadata = metadata

    def wait_for_save(self):
        self.saved_metadata = self.metadata


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "multi"])
def test_async_lmcache_wait_receives_its_bound_metadata(wrapped):
    pytest.importorskip("lmcache")
    from vllm_qaic.distributed.kv_transfer.kv_connector.v1 import (
        qaic_lmcache_connector,
    )

    connector_cls = qaic_lmcache_connector.QaicLMCacheConnectorV1
    lmcache = object.__new__(connector_cls)
    wait = Mock()
    lmcache._lmcache_engine = SimpleNamespace(
        is_async_kv_producer=True, wait_for_save=wait
    )
    lmcache_metadata = KVConnectorMetadata()

    if wrapped:
        other = _NoKwargsConnector()
        other_metadata = KVConnectorMetadata()
        connector = object.__new__(MultiConnector)
        connector._connectors = [lmcache, other]
        connector.bind_connector_metadata(
            MultiKVConnectorMetadata(metadata=(lmcache_metadata, other_metadata))
        )
    else:
        connector = lmcache
        connector.bind_connector_metadata(lmcache_metadata)

    connector.wait_for_save()

    wait.assert_called_once_with(connector_metadata=lmcache_metadata)
    if wrapped:
        assert other.saved_metadata is other_metadata
