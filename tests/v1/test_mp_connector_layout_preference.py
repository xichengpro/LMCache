# SPDX-License-Identifier: Apache-2.0
"""Unit tests for connector_cls.get_required_kvcache_layout."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest


@pytest.fixture
def connector_cls():
    """Import lazily: the connector module initializes process-wide MP
    transfer state at import time, which contaminates later cache-server
    tests when imported at collection. Skips where vLLM is not installed
    (e.g. the LMCache-only unit environment)."""
    module = pytest.importorskip(
        "lmcache.integration.vllm.lmcache_mp_connector",
        reason="requires vLLM",
    )
    return module.LMCacheMPConnector


class LegacyCacheConfig:
    """Cache config without the resolved-layout accessor (pre-vllm#51718)."""


def make_config(use_mla: bool = False, legacy: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(use_mla=use_mla),
        cache_config=(
            LegacyCacheConfig()
            if legacy
            else SimpleNamespace(get_resolved_kv_cache_layout=lambda: None)
        ),
    )


def test_non_mla_defers_to_vllm(connector_cls):
    assert connector_cls.get_required_kvcache_layout(make_config()) is None


def test_mla_defers_to_vllm(connector_cls):
    assert connector_cls.get_required_kvcache_layout(make_config(use_mla=True)) is None


def test_legacy_vllm_gets_legacy_name(connector_cls):
    assert connector_cls.get_required_kvcache_layout(make_config(legacy=True)) is None


def test_missing_model_config_defers(connector_cls):
    config = SimpleNamespace(model_config=None, cache_config=SimpleNamespace())
    assert connector_cls.get_required_kvcache_layout(config) is None


def test_register_kv_caches_projects_transfer_groups(monkeypatch, connector_cls):
    module = pytest.importorskip(
        "lmcache.integration.vllm.lmcache_mp_connector",
        reason="requires vLLM",
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        module,
        "apply_kv_cache_group_edits",
        lambda kv_cache_config, kv_caches, layout_hints=None: kv_caches,
    )

    def fake_create_engine_group_infos_from_vllm(
        kv_cache_config, kv_caches, layout_hints=None, dcp_size=1
    ):
        captured["group_count"] = len(kv_cache_config.kv_cache_groups)
        captured["layer_names"] = list(kv_caches.keys())
        return []

    monkeypatch.setattr(
        module,
        "create_engine_group_infos_from_vllm",
        fake_create_engine_group_infos_from_vllm,
    )
    monkeypatch.setattr(module, "vllm_layout_hints", lambda _config: {})

    connector = connector_cls.__new__(connector_cls)
    connector._vllm_config = SimpleNamespace()
    connector._kv_cache_config = SimpleNamespace(
        transfer_groups=(
            SimpleNamespace(layer_names=["layer.0"]),
            SimpleNamespace(layer_names=["layer.2"]),
        )
    )
    connector._dcp_size = 1
    connector.worker_adapter = MagicMock()
    connector.dispatcher = None

    kv_caches = {
        "layer.0": MagicMock(),
        "layer.1": MagicMock(),
        "layer.2": MagicMock(),
    }

    connector.register_kv_caches(kv_caches)

    assert captured["group_count"] == 2
    assert captured["layer_names"] == ["layer.0", "layer.2"]
    worker_kv_caches = connector.worker_adapter.register_kv_caches.call_args.args[0]
    assert list(worker_kv_caches.keys()) == ["layer.0", "layer.2"]


def test_persistent_prefix_group_ids_drop_non_prefix_cacheable_groups(connector_cls):
    module = pytest.importorskip(
        "lmcache.integration.vllm.lmcache_mp_connector",
        reason="requires vLLM",
    )
    kv_cache_config = SimpleNamespace(
        transfer_group_ids=(0, 1, 2),
        kv_cache_groups=(
            SimpleNamespace(kv_cache_spec=SimpleNamespace(prefix_cacheable=True)),
            SimpleNamespace(kv_cache_spec=SimpleNamespace(prefix_cacheable=False)),
            SimpleNamespace(kv_cache_spec=SimpleNamespace(prefix_cacheable=True)),
        ),
    )

    assert module._persistent_prefix_group_ids_from_config(kv_cache_config) == (0, 2)
