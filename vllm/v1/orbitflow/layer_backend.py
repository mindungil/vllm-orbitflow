# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod

import torch

from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.orbitflow.profiler import OrbitFlowProfile

DEFAULT_LAYER_BACKEND = "vllm.v1.orbitflow.layer_store.OrbitFlowLayerStore"


class OrbitFlowLayerBackend(ABC):
    """Data plane behind an OrbitFlow placement.

    `OrbitFlowLayerPipeline` decides *when* a layer moves; a backend decides
    *how*. The pipeline addresses this interface with request IDs and layer
    names only, so the placement policy stays independent of where offloaded
    KV actually lives.

    The connector constructs a backend with keyword arguments only:
    `layer_names`, `num_resident_layers`, `num_gpu_blocks`,
    `validate_transfers`, `cpu_cache_bytes`, `nvme_path`, `nvme_bytes`, and
    `coalesce_transfers`. A backend that does not use a tier may ignore the
    corresponding argument, but must accept it.
    """

    @abstractmethod
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        """Bind the worker's per-layer GPU KV tensors."""
        raise NotImplementedError

    @abstractmethod
    def begin_batch(
        self,
        request_blocks: dict[str, tuple[tuple[int, ...], ...]],
        released_request_ids: set[str],
        resident_layers: dict[str, frozenset[int]],
        migration_deposit_layers: dict[str, tuple[int, ...]],
        pause_deposit_generations: dict[str, int] | None = None,
        resume_generations: dict[str, int] | None = None,
        request_valid_prefix_blocks: dict[str, int] | None = None,
        request_dirty_block_ranges: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        """Install the placement for the step about to execute."""
        raise NotImplementedError

    @abstractmethod
    def start_load_layer(
        self,
        layer_name: str,
        request_ids: tuple[str, ...] | None = None,
    ) -> None:
        """Begin the H2D transfer for one layer."""
        raise NotImplementedError

    @abstractmethod
    def wait_for_layer(
        self,
        layer_name: str,
        request_ids: tuple[str, ...] | None = None,
    ) -> None:
        """Block compute until this layer's staged KV is readable."""
        raise NotImplementedError

    @abstractmethod
    def store_layer(
        self,
        layer_name: str,
        request_ids: tuple[str, ...] | None = None,
    ) -> None:
        """Begin the D2H transfer for one layer."""
        raise NotImplementedError

    @abstractmethod
    def wait_for_pending_saves(self) -> None:
        """Drain outstanding D2H work before the scheduler advances state."""
        raise NotImplementedError

    @abstractmethod
    def collect_profile(self) -> OrbitFlowProfile:
        """Return measured transfer timings for the next planning epoch."""
        raise NotImplementedError

    @abstractmethod
    def take_completed_deposit_transactions(self) -> tuple[tuple[str, int], ...]:
        """Return and clear `(request_id, generation)` deposits that landed."""
        raise NotImplementedError

    @abstractmethod
    def take_executed_resume_transactions(self) -> tuple[tuple[str, int], ...]:
        """Return and clear `(request_id, generation)` resumes that landed."""
        raise NotImplementedError

    @abstractmethod
    def take_executed_request_ids(self) -> tuple[str, ...]:
        """Return and clear the requests this backend actually transferred."""
        raise NotImplementedError


def resolve_layer_backend(qualname: str | None) -> type[OrbitFlowLayerBackend]:
    """Resolve a backend class, defaulting to OrbitFlow's own data plane."""
    backend_cls = resolve_obj_by_qualname(qualname or DEFAULT_LAYER_BACKEND)
    if not issubclass(backend_cls, OrbitFlowLayerBackend):
        raise TypeError(
            f"{qualname} is not an OrbitFlowLayerBackend subclass; "
            "a replacement data plane must implement the full interface"
        )
    return backend_cls
