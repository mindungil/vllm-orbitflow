# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVCachePlacementPlan,
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
    SupportsKVCacheReconfiguration,
)
from vllm.forward_context import ForwardContext
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheCoordinatorSpec,
    KVCacheGroupSpec,
    KVCacheSpec,
)
from vllm.v1.orbitflow.config import get_orbitflow_extra_config
from vllm.v1.orbitflow.layer_backend import (
    OrbitFlowLayerBackend,
    resolve_layer_backend,
)
from vllm.v1.orbitflow.metadata import (
    OrbitFlowConnectorMetadata,
    OrbitFlowWorkerMetadata,
)
from vllm.v1.orbitflow.runtime import (
    LayerTransferAction,
    OrbitFlowLayerPipeline,
)
from vllm.v1.orbitflow.scheduler import OrbitFlowConnectorScheduler
from vllm.v1.orbitflow.types import BatchPlacement
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request


class OrbitFlowConnector(
    KVConnectorBase_V1, SupportsHMA, SupportsKVCacheReconfiguration
):
    """Layer-wise V1 connector for OrbitFlow's reusable staging pages."""

    # These proposers use only the target model's KV cache. V1 remains the
    # authority for speculative reservation, acceptance/rejection, and block
    # lifetime; OrbitFlow only moves the resulting (possibly provisional) KV
    # pages. Model-based proposers add draft attention/KV topology and need a
    # separate layer-placement implementation before they can be enabled.
    _SUPPORTED_SPECULATIVE_METHODS = frozenset({"ngram", "ngram_gpu"})

    @classmethod
    def customize_kv_cache_groups(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: dict[str, KVCacheSpec],
    ) -> list[KVCacheGroupSpec] | None:
        if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
            raise ValueError(
                "OrbitFlow requires the hybrid KV cache manager because each "
                "attention layer needs an independent block table."
            )
        unsupported = [
            name
            for name, layer_spec in kv_cache_spec.items()
            if not isinstance(layer_spec, FullAttentionSpec)
        ]
        if unsupported:
            raise NotImplementedError(
                "OrbitFlow currently supports dense full-attention layers only; "
                f"unsupported layers: {unsupported}"
            )
        return [
            KVCacheGroupSpec(layer_names=[name], kv_cache_spec=layer_spec)
            for name, layer_spec in kv_cache_spec.items()
        ]

    @classmethod
    def use_packed_kv_cache(
        cls,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
    ) -> bool | None:
        return len(kv_cache_groups) > 1

    @classmethod
    def get_kv_cache_coordinator_spec(
        cls,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
        num_blocks: int,
    ) -> KVCacheCoordinatorSpec | None:
        extra_config = get_orbitflow_extra_config(vllm_config)
        prefetch_distance = int(extra_config.get("prefetch_distance", 2))
        num_staging_banks = int(
            extra_config.get("num_staging_banks", prefetch_distance + 1)
        )
        if num_staging_banks < prefetch_distance + 1:
            raise ValueError("num_staging_banks must be at least prefetch_distance + 1")
        num_layers = len(kv_cache_groups)
        num_resident_layers = int(extra_config.get("num_resident_layers", num_layers))
        requested_config = extra_config.get("num_staging_blocks")
        if requested_config is None:
            if num_resident_layers < num_layers:
                physical_groups = num_resident_layers + num_staging_banks
                requested = max(
                    num_staging_banks,
                    num_blocks * num_staging_banks // physical_groups,
                )
                requested = min(requested, num_blocks - 1)
            else:
                requested = 0
        else:
            requested = int(requested_config)
        if requested < 0:
            raise ValueError("num_staging_blocks must be non-negative")
        if requested >= num_blocks:
            raise ValueError(
                "num_staging_blocks must be smaller than the GPU KV block count"
            )
        if requested and requested < num_staging_banks:
            raise ValueError("num_staging_blocks must be at least num_staging_banks")
        if not 0 <= num_resident_layers <= num_layers:
            raise ValueError(
                "num_resident_layers must be between zero and the model layer count"
            )
        return KVCacheCoordinatorSpec(
            factory="vllm.v1.orbitflow.coordinator.create_kv_cache_coordinator",
            config={
                "num_staging_blocks": requested,
                "num_resident_layers": num_resident_layers,
                "num_staging_banks": num_staging_banks,
            },
        )

    @property
    def load_before_kv_update(self) -> bool:
        return True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ):
        self._validate_config(vllm_config)
        super().__init__(vllm_config, role, kv_cache_config)
        self.connector_scheduler: OrbitFlowConnectorScheduler | None = None
        self._layer_pipeline: OrbitFlowLayerPipeline | None = None
        self._layer_store: OrbitFlowLayerBackend | None = None

        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = OrbitFlowConnectorScheduler(
                vllm_config, kv_cache_config
            )
            return

        layer_names = tuple(
            group.layer_names[0] for group in kv_cache_config.kv_cache_groups
        )
        extra_config = get_orbitflow_extra_config(vllm_config)
        num_resident_layers = int(
            extra_config.get("num_resident_layers", len(layer_names))
        )
        cpu_cache_bytes = extra_config.get("cpu_cache_bytes")
        if cpu_cache_bytes is None:
            cpu_cache_bytes = extra_config.get("cpu_bytes_to_use_per_rank")
        if cpu_cache_bytes is None and "cpu_bytes_to_use" in extra_config:
            cpu_cache_bytes = int(extra_config["cpu_bytes_to_use"]) // (
                vllm_config.parallel_config.world_size
            )
        # OrbitFlow's own data plane is the default. `layer_backend` swaps it
        # for another OrbitFlowLayerBackend without touching the planner.
        backend_cls = resolve_layer_backend(extra_config.get("layer_backend"))
        self._layer_store = backend_cls(
            layer_names=layer_names,
            num_resident_layers=num_resident_layers,
            num_gpu_blocks=kv_cache_config.num_blocks,
            validate_transfers=bool(extra_config.get("validate_transfers", False)),
            cpu_cache_bytes=(
                int(cpu_cache_bytes) if cpu_cache_bytes is not None else None
            ),
            nvme_path=extra_config.get("nvme_path"),
            nvme_bytes=int(extra_config.get("nvme_bytes", 0)),
            coalesce_transfers=bool(extra_config.get("coalesce_transfers", True)),
        )
        self._layer_pipeline = OrbitFlowLayerPipeline(
            layer_names,
            load=self._start_layer_load,
            wait=self._wait_layer_load,
            store=self._store_layer,
        )

    # Worker side.

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        assert isinstance(self._connector_metadata, OrbitFlowConnectorMetadata)
        if (
            self._layer_store is not None
            and self._connector_metadata.request_block_ids is not None
        ):
            placement = self._connector_metadata.placement
            self._layer_store.begin_batch(
                self._connector_metadata.request_block_ids,
                self._connector_metadata.released_request_ids or set(),
                {
                    request.request_id: frozenset(request.gpu_layers)
                    for request in placement.requests
                }
                if placement is not None
                else {},
                self._connector_metadata.migration_deposit_layers or {},
                self._connector_metadata.pause_deposit_generations or {},
                self._connector_metadata.resume_generations or {},
                self._connector_metadata.request_valid_prefix_blocks or {},
                self._connector_metadata.request_dirty_block_ranges or {},
            )
        if (
            self._layer_pipeline is not None
            and self._connector_metadata.placement is not None
        ):
            # The pipeline must never trigger a transfer for a request the
            # layer store has no block mapping for. A placement can still list
            # an admission-deferred or paused request after the scheduler
            # dropped it from request_block_ids.
            self._layer_pipeline.begin_batch(
                self._backed_placement(
                    self._connector_metadata.placement,
                    self._connector_metadata.request_block_ids,
                )
            )

    @staticmethod
    def _backed_placement(
        placement: BatchPlacement,
        request_block_ids: dict[str, tuple[list[int], ...]] | None,
    ) -> BatchPlacement:
        """Restrict a placement to requests with registered GPU blocks."""
        backed = request_block_ids or {}
        requests = tuple(
            request for request in placement.requests if request.request_id in backed
        )
        if len(requests) == len(placement.requests):
            return placement
        return replace(placement, requests=requests)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self._layer_store is not None:
            self._layer_store.register_kv_caches(kv_caches)

    def wait_for_layer_load(self, layer_name: str) -> None:
        if self._layer_pipeline is not None:
            self._layer_pipeline.wait_for_layer(layer_name)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        if self._layer_pipeline is not None:
            self._layer_pipeline.store_layer(layer_name)

    def wait_for_save(self) -> None:
        if self._layer_store is not None:
            self._layer_store.wait_for_pending_saves()

    def shutdown(self) -> None:
        if self.connector_scheduler is not None:
            self.connector_scheduler.close()

    def build_connector_worker_meta(self) -> OrbitFlowWorkerMetadata | None:
        if self._layer_store is None:
            return None
        profile = self._layer_store.collect_profile()
        return OrbitFlowWorkerMetadata(
            compute_ms=profile.compute_ms,
            compute_layers=profile.compute_layers,
            h2d_ms=profile.h2d_ms,
            h2d_bytes=profile.h2d_bytes,
            d2h_ms=profile.d2h_ms,
            d2h_bytes=profile.d2h_bytes,
            completed_deposit_transactions=(
                self._layer_store.take_completed_deposit_transactions()
            ),
            executed_resume_transactions=(
                self._layer_store.take_executed_resume_transactions()
            ),
            executed_request_ids=(self._layer_store.take_executed_request_ids()),
        )

    def _start_layer_load(self, action: LayerTransferAction) -> None:
        if self._layer_store is not None:
            assert self._layer_pipeline is not None
            self._layer_store.start_load_layer(
                self._layer_pipeline.layer_names[action.layer_index],
                action.request_ids,
            )

    def _wait_layer_load(self, action: LayerTransferAction) -> None:
        if self._layer_store is not None:
            assert self._layer_pipeline is not None
            self._layer_store.wait_for_layer(
                self._layer_pipeline.layer_names[action.layer_index],
                action.request_ids,
            )

    def _store_layer(self, action: LayerTransferAction) -> None:
        if self._layer_store is not None:
            assert self._layer_pipeline is not None
            self._layer_store.store_layer(
                self._layer_pipeline.layer_names[action.layer_index],
                action.request_ids,
            )

    # Scheduler side.

    def prepare_kv_cache_placement(self, requests, step):
        assert self.connector_scheduler is not None
        placement = self.connector_scheduler.prepare_requests(list(requests), step)
        return KVCachePlacementPlan(
            held_request_ids=frozenset(
                (
                    *placement.paused_request_ids,
                    *placement.admission_deferred_request_ids,
                )
            ),
            resident_groups={
                request.request_id: request.gpu_layers for request in placement.requests
            },
        )

    def take_ready_kv_cache_migrations(
        self, available_blocks=None, in_flight_request_ids=frozenset()
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_ready_migrations(
            available_blocks, in_flight_request_ids
        )

    def take_fenced_kv_cache_request_ids(self):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_fenced_migration_request_ids()

    def is_kv_cache_detach(self, request_id):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.is_pause_detach(request_id)

    def mark_kv_cache_detached(self, request_ids):
        assert self.connector_scheduler is not None
        self.connector_scheduler.mark_pause_detached(request_ids)

    def take_kv_cache_resume_requests(self):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_resume_requests()

    def mark_kv_cache_resume_allocated(self, allocated_blocks):
        assert self.connector_scheduler is not None
        self.connector_scheduler.mark_resume_allocated(allocated_blocks)

    def rollback_kv_cache_resume_allocation(self, request_id, reason):
        assert self.connector_scheduler is not None
        self.connector_scheduler.rollback_resume_allocation(request_id, reason)

    def cancel_kv_cache_resume_allocation(self, request_id, reason):
        assert self.connector_scheduler is not None
        self.connector_scheduler.cancel_resume_allocation(request_id, reason)

    def take_completed_kv_cache_resumes(self):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.take_completed_resumes()

    def sync_kv_cache_block_ids(self, request_block_ids):
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_migrated_block_ids(request_block_ids)

    def create_output_pacing_policy(self):
        extra_config = get_orbitflow_extra_config(self._vllm_config)
        if not bool(extra_config.get("enable_token_deposit", False)):
            return None
        from vllm.v1.orbitflow.token_deposit import OrbitFlowTokenDeposit

        return OrbitFlowTokenDeposit(
            slo_ratio=float(extra_config.get("token_deposit_slo_ratio", 1.0)),
            default_tbt_slo_ms=float(extra_config.get("tbt_slo_ms", 100.0)),
        )

    def update_output_pacing_backlog(self, token_counts):
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_token_deposits(token_counts)

    def on_new_request(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        return 0, False

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        return None

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        if self.connector_scheduler is not None:
            self.connector_scheduler.request_finished(request.request_id)
        return False, None

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished(request, [])

    def take_events(self) -> Iterable[KVCacheEvent]:
        return ()

    @staticmethod
    def _validate_config(vllm_config: VllmConfig) -> None:
        parallel_config = vllm_config.parallel_config
        extra_config = get_orbitflow_extra_config(vllm_config)
        if (
            bool(extra_config.get("enable_token_deposit", False))
            and parallel_config.data_parallel_size != 1
        ):
            raise NotImplementedError(
                "OrbitFlow Token Deposit does not support data parallelism yet"
            )
        if parallel_config.pipeline_parallel_size != 1:
            raise NotImplementedError(
                "OrbitFlow does not support pipeline parallelism yet"
            )
        speculative_config = vllm_config.speculative_config
        if (
            speculative_config is not None
            and speculative_config.method
            not in OrbitFlowConnector._SUPPORTED_SPECULATIVE_METHODS
        ):
            raise NotImplementedError(
                "OrbitFlow supports V1 speculative decoding only with "
                "target-KV-only ngram proposers (ngram or ngram_gpu); "
                f"unsupported method: {speculative_config.method!r}"
            )
        if vllm_config.cache_config.enable_prefix_caching:
            raise NotImplementedError(
                "OrbitFlow requires prefix caching to be disabled"
            )

    @classmethod
    def requires_piecewise_for_cudagraph(cls, extra_config) -> bool:
        return True
