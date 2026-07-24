# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock, patch

import pytest
import torch

from vllm.v1.orbitflow.layer_store import OrbitFlowLayerStore


def test_transfer_validation_runs_once_per_layer_and_batch() -> None:
    store = OrbitFlowLayerStore(("layer.0",), 0, 1, validate_transfers=True)
    store._has_offloaded_request = Mock(return_value=True)
    store.start_load_layer = Mock()
    load_event = Mock()
    store._load_events["layer.0"] = [load_event]
    store._kv_caches["layer.0"] = Mock(device="cuda")
    store._active_request_ids = ("request",)
    store._validate_layer = Mock()
    store._profiler = Mock()

    with patch("torch.cuda.current_stream", return_value=Mock()):
        store.wait_for_layer("layer.0")
        store.wait_for_layer("layer.0")

    store._validate_layer.assert_called_once_with(
        "layer.0", 0, ("request",)
    )
    load_event.synchronize.assert_called_once_with()


def test_contiguous_runs_coalesce_adjacent_blocks() -> None:
    assert OrbitFlowLayerStore._contiguous_runs((5, 6, 7, 12, 13, 2)) == [
        (0, 5, 3),
        (3, 12, 2),
        (5, 2, 1),
    ]


def test_store_range_uses_dirty_blocks_except_for_deposit() -> None:
    store = OrbitFlowLayerStore(("layer.0",), 0, 8)
    store._dirty_block_ranges = {"request": (2, 4)}

    assert store._store_block_range("request", 0, 6) == (2, 4)

    store._deposit_layers = {"request": frozenset({0})}
    assert store._store_block_range("request", 0, 6) == (0, 6)


def test_deposit_completion_is_reported_once() -> None:
    store = OrbitFlowLayerStore(("layer.0",), 0, 1)
    store._deposit_layers = {"request": frozenset({0})}

    store.wait_for_pending_saves()

    assert store.take_completed_deposit_request_ids() == ("request",)
    assert store.take_completed_deposit_request_ids() == ()


def test_executed_requests_are_reported_once() -> None:
    store = OrbitFlowLayerStore(("layer.0",), 0, 1)
    store._executed_request_ids = {"a", "b"}

    assert store.take_executed_request_ids() == ("a", "b")
    assert store.take_executed_request_ids() == ()


def test_promoted_layer_keeps_cpu_arena_until_force_load() -> None:
    store = OrbitFlowLayerStore(("layer.0",), 1, 1)
    store._resident_layers = {"request": frozenset({0})}
    store._deposit_layers = {}
    store._force_load_layers = {"request": frozenset({0})}

    assert store._needs_cpu_arena("request", 0)
    assert store._needs_load("request", 0)
    store.wait_for_pending_saves()
    assert store._force_load_layers == {"request": frozenset({0})}


def test_resident_deposit_layer_requires_store() -> None:
    store = OrbitFlowLayerStore(("layer.0",), 1, 1)
    store._resident_layers = {"request": frozenset({0})}
    store._deposit_layers = {"request": frozenset({0})}

    assert store._needs_store("request", 0)


def test_force_loaded_resident_backing_is_released() -> None:
    store = OrbitFlowLayerStore(("layer.0",), 1, 1)
    key = ("request", "layer.0")
    store._cpu[key] = torch.zeros(1)
    store._resident_layers = {"request": frozenset({0})}
    store._force_load_layers = {"request": frozenset({0})}
    store._completed_force_loads = {("request", 0)}

    store.wait_for_pending_saves()

    assert key not in store._cpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires pinned memory")
def test_nvme_spill_and_reload(tmp_path) -> None:
    store = OrbitFlowLayerStore(
        ("layer.0",),
        0,
        1,
        cpu_cache_bytes=16,
        nvme_path=str(tmp_path),
        nvme_bytes=64,
    )
    first = ("request", "layer.0")
    second = ("request", "layer.1")
    store._cpu[first] = torch.arange(4, dtype=torch.float32)
    store._last_access[first] = 1

    store._make_cpu_room(16, exclude={second})

    assert first not in store._cpu
    assert first in store._nvme
    assert torch.equal(
        store._get_cpu(first), torch.arange(4, dtype=torch.float32)
    )
