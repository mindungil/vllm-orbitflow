# SPDX-License-Identifier: Apache-2.0

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.orbitflow.block_manager import OrbitFlowStagingBlockManager


def _pool(num_blocks: int = 16) -> BlockPool:
    return BlockPool(
        num_gpu_blocks=num_blocks,
        enable_caching=False,
        hash_block_size=16,
        enable_kv_cache_events=False,
    )


def test_staging_assignments_are_request_disjoint_and_layer_reusable():
    pool = _pool()
    manager = OrbitFlowStagingBlockManager(pool, 6)

    a = manager.assign("a", 2)
    b = manager.assign("b", 3)
    assert set(a.block_ids).isdisjoint(b.block_ids)
    assert manager.assign("a", 2) == a
    assert manager.get_assignment_count("a") == 2
    assert manager.get_assignment_count("b") == 3
    assert pool.get_num_free_blocks() == 9


def test_staging_release_reuses_physical_blocks():
    manager = OrbitFlowStagingBlockManager(_pool(), 4)
    old = manager.assign("a", 3)
    manager.release("a")
    assert manager.get_assignment_count("a") == 0
    new = manager.assign("b", 3)
    assert set(old.block_ids) == set(new.block_ids)


def test_all_offloaded_layers_share_one_request_assignment():
    manager = OrbitFlowStagingBlockManager(_pool(20), 9)
    assignment = manager.assign("a", 2)

    assert manager.assign("a", 2) == assignment
    assert manager.as_virtual_blocks("a", 2)[0].block_id == assignment.block_ids[0]
