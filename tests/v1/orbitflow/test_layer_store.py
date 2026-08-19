# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock, patch

import pytest
import torch

from vllm.v1.orbitflow.layer_backend import (
    DEFAULT_LAYER_BACKEND,
    OrbitFlowLayerBackend,
    resolve_layer_backend,
)
from vllm.v1.orbitflow.layer_store import LayerKVRegion, OrbitFlowLayerStore


def test_layer_region_resolves_block_axis_and_page_size() -> None:
    tensor = torch.empty((2, 5, 3), dtype=torch.float16)

    region = LayerKVRegion.from_tensor("layer.0", 0, tensor, num_blocks=5)

    assert region.layer_name == "layer.0"
    assert region.layer_index == 0
    assert region.blocks.shape == (5, 2, 3)
    assert region.page_size_bytes == 12
    assert region.block_stride_bytes == 6


def test_layer_region_rejects_ambiguous_block_axis() -> None:
    tensor = torch.empty((3, 2, 3))

    with pytest.raises(RuntimeError, match="cannot identify KV cache block dimension"):
        LayerKVRegion.from_tensor("layer.0", 0, tensor, num_blocks=3)


def test_register_kv_caches_tracks_distinct_page_sizes() -> None:
    store = OrbitFlowLayerStore(("small", "large"), 0, 3)
    backing = torch.empty(3 * 24, dtype=torch.int8)
    caches = {
        "small": torch.as_strided(backing, (3, 8), (24, 1)),
        "large": torch.as_strided(backing, (3, 16), (24, 1), storage_offset=8),
    }

    with patch("torch.cuda.Stream", return_value=Mock()):
        store.register_kv_caches(caches)

    assert store._regions["small"].page_size_bytes == 8
    assert store._regions["large"].page_size_bytes == 16
    assert store._regions["small"].block_stride_bytes == 24
    assert store._regions["large"].block_stride_bytes == 24


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_static_layer_copy_round_trips_distinct_page_sizes() -> None:
    store = OrbitFlowLayerStore(("small", "large"), 0, 3)
    backing = torch.empty(3 * 24, dtype=torch.int8, device="cuda")
    caches = {
        "small": torch.as_strided(backing, (3, 8), (24, 1)),
        "large": torch.as_strided(backing, (3, 16), (24, 1), storage_offset=8),
    }
    store.register_kv_caches(caches)
    store.begin_batch(
        {"request": ((0,), (1,))},
        set(),
        {"request": frozenset()},
        {},
    )
    expected_small = torch.arange(8, dtype=torch.int8, device="cuda")
    expected_large = torch.arange(16, dtype=torch.int8, device="cuda") + 20
    caches["small"][0] = expected_small
    caches["large"][1] = expected_large

    store.store_layer("small", ("request",))
    store.store_layer("large", ("request",))
    store.wait_for_pending_saves()
    caches["small"].zero_()
    caches["large"].zero_()
    store.start_load_layer("small", ("request",))
    store.start_load_layer("large", ("request",))
    store.wait_for_pending_saves()

    assert torch.equal(caches["small"][0], expected_small)
    assert torch.equal(caches["large"][1], expected_large)


def test_transfer_validation_runs_once_per_layer_and_batch() -> None:
    store = OrbitFlowLayerStore(("layer.0",), 0, 1, validate_transfers=True)
    store._has_offloaded_request = Mock(return_value=True)
    store.start_load_layer = Mock()
    load_event = Mock()
    store._load_events["layer.0"] = [load_event]
    store._regions["layer.0"] = LayerKVRegion("layer.0", 0, Mock(device="cuda"))
    store._active_request_ids = ("request",)
    store._validate_layer = Mock()
    store._profiler = Mock()

    with patch("torch.cuda.current_stream", return_value=Mock()):
        store.wait_for_layer("layer.0")
        store.wait_for_layer("layer.0")

    store._validate_layer.assert_called_once_with("layer.0", 0, ("request",))
    load_event.synchronize.assert_called_once_with()


def test_contiguous_runs_coalesce_adjacent_blocks() -> None:
    assert OrbitFlowLayerStore._contiguous_runs((5, 6, 7, 12, 13, 2)) == [
        (0, 5, 3),
        (3, 12, 2),
        (5, 2, 1),
    ]


@pytest.mark.parametrize(
    ("is_store", "source_access_any"), [(False, True), (True, False)]
)
def test_copy_segments_uses_one_batched_dma_submission(
    is_store: bool, source_access_any: bool
) -> None:
    sources = [torch.arange(4, dtype=torch.float32), torch.arange(3)]
    targets = [torch.zeros_like(source) for source in sources]
    store = OrbitFlowLayerStore(("layer.0",), 0, 1)

    with patch("vllm.v1.orbitflow.layer_store.ops.swap_blocks_batch") as batch_copy:
        store._copy_segments(
            list(zip(sources, targets, strict=True)), is_store=is_store
        )

    batch_copy.assert_called_once()
    src_ptrs, dst_ptrs, sizes = batch_copy.call_args.args
    assert src_ptrs.tolist() == [source.data_ptr() for source in sources]
    assert dst_ptrs.tolist() == [target.data_ptr() for target in targets]
    assert sizes.tolist() == [source.nbytes for source in sources]
    assert batch_copy.call_args.kwargs == {"is_src_access_order_any": source_access_any}


def test_batched_dma_failure_is_propagated_to_engine() -> None:
    source = torch.arange(4, dtype=torch.float32)
    target = torch.zeros_like(source)
    store = OrbitFlowLayerStore(("layer.0",), 0, 1)

    with (
        patch(
            "vllm.v1.orbitflow.layer_store.ops.swap_blocks_batch",
            side_effect=RuntimeError("injected DMA failure"),
        ),
        pytest.raises(RuntimeError, match="injected DMA failure"),
    ):
        store._copy_segments([(source, target)], is_store=False)


def test_dma_descriptor_buffers_are_reused_and_grow_geometrically() -> None:
    store = OrbitFlowLayerStore(("layer.0",), 0, 1)

    first = store._dma_descriptors("h2d", 2, torch.int64)
    reused = store._dma_descriptors("h2d", 1, torch.int64)
    grown = store._dma_descriptors("h2d", 3, torch.int64)

    assert reused[0].data_ptr() == first[0].data_ptr()
    assert grown[0].data_ptr() != first[0].data_ptr()
    assert store._dma_descriptor_buffers["h2d"][0].numel() == 4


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

    assert store.take_completed_deposit_transactions() == (("request", 0),)
    assert store.take_completed_deposit_transactions() == ()


def test_executed_requests_are_reported_once() -> None:
    store = OrbitFlowLayerStore(("layer.0",), 0, 1)
    store._executed_request_ids = {"a", "b"}

    assert store.take_executed_request_ids() == ("a", "b")
    assert store.take_executed_request_ids() == ()


def test_executed_resume_transaction_keeps_generation() -> None:
    store = OrbitFlowLayerStore(("layer.0",), 0, 1)
    store._executed_request_ids = {"resume", "ordinary"}
    store._active_resume_generations = {"resume": 3}

    assert store.take_executed_resume_transactions() == (("resume", 3),)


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
    assert torch.equal(store._get_cpu(first), torch.arange(4, dtype=torch.float32))


def test_layer_backend_defaults_to_the_orbitflow_data_plane() -> None:
    assert resolve_layer_backend(None) is OrbitFlowLayerStore
    assert resolve_layer_backend(DEFAULT_LAYER_BACKEND) is OrbitFlowLayerStore
    assert issubclass(OrbitFlowLayerStore, OrbitFlowLayerBackend)


def test_layer_backend_covers_the_whole_connector_call_surface() -> None:
    # The connector must not reach past this interface into a concrete backend.
    assert OrbitFlowLayerBackend.__abstractmethods__ == frozenset(
        {
            "register_kv_caches",
            "begin_batch",
            "start_load_layer",
            "wait_for_layer",
            "store_layer",
            "wait_for_pending_saves",
            "collect_profile",
            "take_completed_deposit_transactions",
            "take_executed_resume_transactions",
            "take_executed_request_ids",
        }
    )


def test_layer_backend_rejects_a_class_outside_the_interface() -> None:
    with pytest.raises(TypeError, match="OrbitFlowLayerBackend"):
        resolve_layer_backend("vllm.v1.orbitflow.planner.OrbitFlowPlanner")
