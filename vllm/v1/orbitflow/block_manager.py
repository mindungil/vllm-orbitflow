# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock


@dataclass(frozen=True, slots=True)
class StagingAssignment:
    request_id: str
    block_ids: tuple[int, ...]


class OrbitFlowStagingBlockManager:
    """Owns physical GPU blocks reused by every non-resident layer.

    Assignments are request-scoped so requests within one attention layer do
    not alias each other. Different layers deliberately receive the same
    assignment and are serialized by the attention-layer transfer hooks.
    """

    def __init__(
        self,
        block_pool: BlockPool,
        num_staging_blocks: int,
    ) -> None:
        if num_staging_blocks <= 0:
            raise ValueError("num_staging_blocks must be positive")
        if num_staging_blocks >= block_pool.num_gpu_blocks:
            raise ValueError("staging must leave at least one resident block")
        self._block_pool = block_pool
        self._blocks = tuple(block_pool.get_new_blocks(num_staging_blocks))
        block_ids = sorted(block.block_id for block in self._blocks)
        # pop() returns ascending IDs, preserving contiguous DMA runs.
        self._free_ids = list(reversed(block_ids))
        self._assignments: dict[str, tuple[int, ...]] = {}

    @property
    def block_ids(self) -> tuple[int, ...]:
        return tuple(block.block_id for block in self._blocks)

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_ids)

    def get_assignment_count(self, request_id: str) -> int:
        return len(self._assignments.get(request_id, ()))

    def assign(self, request_id: str, num_blocks: int) -> StagingAssignment:
        if num_blocks < 0:
            raise ValueError("num_blocks must be non-negative")
        current = self._assignments.get(request_id, ())
        missing = num_blocks - len(current)
        if missing > len(self._free_ids):
            raise MemoryError(
                f"request {request_id} needs {missing} more staging blocks "
                f"but only {len(self._free_ids)} are free"
            )
        if missing > 0:
            current += tuple(self._free_ids.pop() for _ in range(missing))
            self._assignments[request_id] = current
        return StagingAssignment(request_id, current[:num_blocks])

    def release(self, request_id: str) -> None:
        block_ids = self._assignments.pop(request_id, ())
        self._free_ids.extend(reversed(block_ids))

    def as_virtual_blocks(self, request_id: str, num_blocks: int) -> list[KVCacheBlock]:
        assignment = self.assign(request_id, num_blocks)
        # These metadata objects are intentionally detached from BlockPool.
        # The pool owns one reserved object per physical staging ID; virtual
        # objects only carry IDs into per-layer block tables.
        return [KVCacheBlock(block_id) for block_id in assignment.block_ids]
