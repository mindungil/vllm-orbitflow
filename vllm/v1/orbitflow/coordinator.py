# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Mapping, Sequence
from typing import Any

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import (
    KVCacheCoordinator,
    KVCacheCoordinatorNoPrefixCache,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.orbitflow.block_manager import OrbitFlowStagingBlockManager


class OrbitFlowKVCacheCoordinator(KVCacheCoordinatorNoPrefixCache):
    """No-prefix coordinator with resident groups and virtual staging groups."""

    def __init__(
        self,
        *args,
        num_resident_groups: int,
        num_staging_blocks: int,
        num_staging_banks: int,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._num_resident = num_resident_groups
        self._request_resident_groups: dict[str, frozenset[int]] = {}
        self.staging = OrbitFlowStagingBlockManager(
            self.block_pool, num_staging_blocks, num_staging_banks
        )

    def set_request_resident_groups(
        self, request_id: str, resident_groups: frozenset[int]
    ) -> None:
        if any(
            manager.req_to_blocks.get(request_id)
            for manager in self.single_type_managers
        ):
            current = self._resident_groups(request_id)
            if current != resident_groups:
                raise RuntimeError(
                    "cannot change group residence while request blocks are allocated"
                )
            return
        num_groups = len(self.single_type_managers)
        if any(group < 0 or group >= num_groups for group in resident_groups):
            raise ValueError("resident group index is out of range")
        self._request_resident_groups[request_id] = resident_groups

    def _resident_groups(self, request_id: str) -> frozenset[int]:
        return self._request_resident_groups.get(
            request_id, frozenset(range(self._num_resident))
        )

    def reconfigure_requests(self, targets: dict[str, frozenset[int]]) -> None:
        num_groups = len(self.single_type_managers)
        current = {
            request_id: self._resident_groups(request_id) for request_id in targets
        }
        if any(
            group < 0 or group >= num_groups
            for resident_groups in targets.values()
            for group in resident_groups
        ):
            raise ValueError("resident group index is out of range")

        for request_id, resident_groups in targets.items():
            used_banks = {
                group % self.staging.num_banks
                for group in range(num_groups)
                if group not in resident_groups
            }
            for bank in range(self.staging.num_banks):
                if bank not in used_banks:
                    self.staging.release_bank(request_id, bank)

        for request_id, resident_groups in targets.items():
            for group in sorted(current[request_id] - resident_groups):
                manager = self.single_type_managers[group]
                old_blocks = manager.pop_blocks_for_free(request_id)
                required = len(old_blocks)
                bank = group % self.staging.num_banks
                virtual = self.staging.as_virtual_blocks(request_id, required, bank)
                manager.req_to_blocks[request_id] = virtual
                manager.num_cached_block[request_id] = 0
                self.block_pool.free_blocks(reversed(old_blocks))

        for request_id, resident_groups in targets.items():
            for group in sorted(resident_groups - current[request_id]):
                manager = self.single_type_managers[group]
                virtual = manager.req_to_blocks.pop(request_id, [])
                manager.num_cached_block.pop(request_id, None)
                permanent = self.block_pool.get_new_blocks(len(virtual))
                manager.req_to_blocks[request_id] = permanent
                manager.num_cached_block[request_id] = 0

        self._request_resident_groups.update(targets)

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
    ) -> int:
        count = 0
        resident_groups = self._resident_groups(request_id)
        for group, manager in enumerate(self.single_type_managers):
            if group not in resident_groups:
                continue
            count += manager.get_num_blocks_to_allocate(
                request_id,
                num_tokens,
                new_computed_blocks[group],
                total_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
            )
        offloaded = [
            group
            for group in range(len(self.single_type_managers))
            if group not in resident_groups
        ]
        if offloaded:
            first_offloaded = offloaded[0]
            block_size = self.single_type_managers[first_offloaded].block_size
            required = cdiv(num_tokens, block_size)
            current = len(
                self.single_type_managers[first_offloaded].req_to_blocks.get(
                    request_id, ()
                )
            )
            if required > current + self.staging.num_free_blocks:
                return self.block_pool.num_gpu_blocks
        return count

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        num_encoder_tokens: int = 0,
    ) -> tuple[list[KVCacheBlock], ...]:
        allocated: list[list[KVCacheBlock]] = []
        staging_blocks_by_bank: dict[int, list[KVCacheBlock]] = {}
        resident_groups = self._resident_groups(request_id)
        for group, manager in enumerate(self.single_type_managers):
            if group in resident_groups:
                allocated.append(
                    manager.allocate_new_blocks(
                        request_id, num_tokens, num_tokens_main_model
                    )
                )
                continue
            required = cdiv(num_tokens, manager.block_size)
            current = manager.req_to_blocks[request_id]
            bank = group % self.staging.num_banks
            staging_blocks = staging_blocks_by_bank.get(bank)
            if staging_blocks is None:
                staging_blocks = self.staging.as_virtual_blocks(
                    request_id, required, bank
                )
                staging_blocks_by_bank[bank] = staging_blocks
            new_blocks = staging_blocks[len(current) : required]
            current.extend(new_blocks)
            manager.num_cached_block[request_id] = 0
            allocated.append(new_blocks)
        return tuple(allocated)

    def free(self, request_id: str) -> None:
        resident_groups = self._resident_groups(request_id)
        for group, manager in enumerate(self.single_type_managers):
            if group in resident_groups:
                manager.free(request_id)
            else:
                manager.req_to_blocks.pop(request_id, None)
                manager.num_cached_block.pop(request_id, None)
        self.staging.release(request_id)
        self._request_resident_groups.pop(request_id, None)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        blocks: list[KVCacheBlock] = []
        resident_groups = self._resident_groups(request_id)
        for group, manager in enumerate(self.single_type_managers):
            if group in resident_groups:
                blocks.extend(manager.pop_blocks_for_free(request_id))
            else:
                manager.req_to_blocks.pop(request_id, None)
                manager.num_cached_block.pop(request_id, None)
        self.staging.release(request_id)
        self._request_resident_groups.pop(request_id, None)
        return blocks

    def get_allocation_counts(self, request_id: str) -> tuple[int, int]:
        resident_groups = self._resident_groups(request_id)
        resident = sum(
            len(manager.req_to_blocks.get(request_id, ()))
            for group, manager in enumerate(self.single_type_managers)
            if group in resident_groups
        )
        return resident, self.staging.get_assignment_count(request_id)


def create_kv_cache_coordinator(
    *,
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    max_num_batched_tokens: int,
    use_eagle: bool,
    enable_caching: bool,
    enable_kv_cache_events: bool,
    dcp_world_size: int,
    pcp_world_size: int,
    scheduler_block_size: int,
    hash_block_size: int,
    metrics_collector: KVCacheMetricsCollector | None,
    coordinator_config: Mapping[str, Any],
) -> KVCacheCoordinator:
    if enable_caching:
        raise ValueError("layer-reused staging requires prefix caching to be disabled")
    num_staging_blocks = int(coordinator_config["num_staging_blocks"])
    if not num_staging_blocks:
        return KVCacheCoordinatorNoPrefixCache(
            kv_cache_config,
            max_model_len,
            max_num_batched_tokens,
            use_eagle,
            enable_kv_cache_events,
            dcp_world_size,
            pcp_world_size,
            scheduler_block_size,
            hash_block_size,
            metrics_collector,
        )
    return OrbitFlowKVCacheCoordinator(
        kv_cache_config,
        max_model_len,
        max_num_batched_tokens,
        use_eagle,
        enable_kv_cache_events,
        dcp_world_size,
        pcp_world_size,
        scheduler_block_size,
        hash_block_size,
        metrics_collector,
        num_resident_groups=int(coordinator_config["num_resident_layers"]),
        num_staging_blocks=num_staging_blocks,
        num_staging_banks=int(coordinator_config["num_staging_banks"]),
    )
