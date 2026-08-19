# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.orbitflow.layer_backend import OrbitFlowLayerBackend
from vllm.v1.orbitflow.profiler import (
    OrbitFlowProfile,
    OrbitFlowRuntimeProfiler,
)

logger = init_logger(__name__)


@dataclass(frozen=True, slots=True)
class LayerKVRegion:
    """Resolved GPU block region for one logical attention layer."""

    layer_name: str
    layer_index: int
    blocks: torch.Tensor

    @classmethod
    def from_tensor(
        cls,
        layer_name: str,
        layer_index: int,
        tensor: torch.Tensor,
        num_blocks: int,
    ) -> "LayerKVRegion":
        block_dims = [
            dim for dim, size in enumerate(tensor.shape) if size == num_blocks
        ]
        if len(block_dims) != 1:
            raise RuntimeError(
                f"cannot identify KV cache block dimension for {layer_name!r} "
                f"from shape {tuple(tensor.shape)} and num_blocks={num_blocks}"
            )
        return cls(
            layer_name=layer_name,
            layer_index=layer_index,
            blocks=tensor.movedim(block_dims[0], 0),
        )

    @property
    def page_size_bytes(self) -> int:
        return self.blocks[0].nbytes

    @property
    def block_stride_bytes(self) -> int:
        return self.blocks.stride(0) * self.blocks.element_size()


class OrbitFlowLayerStore(OrbitFlowLayerBackend):
    """Pinned-CPU backing for layer-reused GPU staging blocks."""

    def __init__(
        self,
        layer_names: tuple[str, ...],
        num_resident_layers: int,
        num_gpu_blocks: int,
        validate_transfers: bool = False,
        cpu_cache_bytes: int | None = None,
        nvme_path: str | None = None,
        nvme_bytes: int = 0,
        coalesce_transfers: bool = True,
    ):
        self._layer_names = layer_names
        self._layer_indices = {name: i for i, name in enumerate(layer_names)}
        self._num_resident = num_resident_layers
        self._num_gpu_blocks = num_gpu_blocks
        self._validate_transfers = validate_transfers
        self._cpu_cache_bytes = cpu_cache_bytes
        self._nvme_path = Path(nvme_path).expanduser() if nvme_path else None
        self._nvme_bytes = nvme_bytes
        self._coalesce_transfers = coalesce_transfers
        if self._cpu_cache_bytes is not None and self._cpu_cache_bytes <= 0:
            raise ValueError("cpu_cache_bytes must be positive")
        if self._nvme_bytes < 0:
            raise ValueError("nvme_bytes must be non-negative")
        if self._nvme_path is not None:
            if self._nvme_bytes <= 0:
                raise ValueError("nvme_bytes must be positive with nvme_path")
            self._nvme_path.mkdir(parents=True, exist_ok=True)
        self._regions: dict[str, LayerKVRegion] = {}
        self._request_blocks: dict[str, tuple[tuple[int, ...], ...]] = {}
        self._active_request_ids: tuple[str, ...] = ()
        self._resident_layers: dict[str, frozenset[int]] = {}
        self._deposit_layers: dict[str, frozenset[int]] = {}
        self._completed_deposit_transactions: set[tuple[str, int]] = set()
        self._executed_request_ids: set[str] = set()
        self._active_resume_generations: dict[str, int] = {}
        self._deposit_generations: dict[str, int] = {}
        self._force_load_layers: dict[str, frozenset[int]] = {}
        self._valid_prefix_blocks: dict[str, int] = {}
        self._dirty_block_ranges: dict[str, tuple[int, int]] = {}
        self._completed_force_loads: set[tuple[str, int]] = set()
        self._cpu: dict[tuple[str, str], torch.Tensor] = {}
        self._nvme: dict[
            tuple[str, str], tuple[Path, tuple[int, ...], torch.dtype, int]
        ] = {}
        self._last_access: dict[tuple[str, str], int] = {}
        self._access_clock = 0
        self._stream: torch.cuda.Stream | None = None
        self._load_events: dict[str, list[torch.cuda.Event]] = {}
        self._loaded_requests: dict[str, set[str]] = {}
        self._validated_layers: set[tuple[str, str]] = set()
        self._batch_dma_logged: set[str] = set()
        self._dma_descriptor_buffers: dict[
            str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._profiler = OrbitFlowRuntimeProfiler()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        missing = set(self._layer_names) - kv_caches.keys()
        if missing:
            raise KeyError(f"missing OrbitFlow KV caches: {sorted(missing)}")
        self._regions = {
            layer_name: LayerKVRegion.from_tensor(
                layer_name,
                layer_index,
                kv_caches[layer_name],
                self._num_gpu_blocks,
            )
            for layer_index, layer_name in enumerate(self._layer_names)
        }
        devices = {region.blocks.device for region in self._regions.values()}
        if len(devices) != 1:
            raise ValueError("all OrbitFlow KV regions must use the same device")
        (device,) = devices
        self._stream = torch.cuda.Stream(device=device)

    def begin_batch(
        self,
        request_blocks: dict[str, tuple[tuple[int, ...], ...]],
        finished_request_ids: set[str],
        resident_layers: dict[str, frozenset[int]],
        migration_deposit_layers: dict[str, tuple[int, ...]],
        pause_deposit_generations: dict[str, int] | None = None,
        resume_generations: dict[str, int] | None = None,
        request_valid_prefix_blocks: dict[str, int] | None = None,
        request_dirty_block_ranges: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        topology_changed = bool(finished_request_ids)
        for req_id, groups in request_blocks.items():
            previous = self._request_blocks.get(req_id)
            if previous is None or any(
                len(old) != len(new) for old, new in zip(previous, groups, strict=True)
            ):
                topology_changed = True
                break
        # A previous D2H may still target an arena that must now be resized or
        # released. Fence only topology changes; steady-state decode remains
        # fully asynchronous across scheduler steps.
        if topology_changed and self._stream is not None:
            self._stream.synchronize()
        for req_id in finished_request_ids:
            self.release(req_id)
        old_blocks = dict(self._request_blocks)
        old_residence = dict(self._resident_layers)
        self._request_blocks.update(request_blocks)
        self._resident_layers.update(resident_layers)
        self._deposit_layers = {
            req_id: frozenset(layers)
            for req_id, layers in migration_deposit_layers.items()
        }
        self._deposit_generations = dict(pause_deposit_generations or {})
        self._active_resume_generations = dict(resume_generations or {})
        self._valid_prefix_blocks = request_valid_prefix_blocks or {}
        self._dirty_block_ranges = request_dirty_block_ranges or {}
        for req_id, groups in request_blocks.items():
            previous_groups = old_blocks.get(req_id)
            previous_resident = old_residence.get(req_id, frozenset())
            request_resident = resident_layers.get(req_id, frozenset())
            forced = {
                layer
                for layer, group in enumerate(groups)
                if (
                    previous_groups is not None
                    and tuple(previous_groups[layer]) != tuple(group)
                    and layer in request_resident
                    and (
                        layer not in previous_resident
                        or self._has_backing(req_id, layer)
                    )
                )
            }
            forced.update(
                layer
                for layer in self._force_load_layers.get(req_id, ())
                if layer in request_resident
            )
            if forced:
                self._force_load_layers[req_id] = frozenset(forced)
                logger.info(
                    "OrbitFlow force-loading promoted layers for %s: %s",
                    req_id,
                    tuple(sorted(forced)),
                )
            else:
                self._force_load_layers.pop(req_id, None)
        self._active_request_ids = tuple(request_blocks)
        self._executed_request_ids.clear()
        for layer_idx in range(len(self._layer_names)):
            owners: dict[int, str] = {}
            for req_id, groups in request_blocks.items():
                for gpu_id in groups[layer_idx]:
                    previous_owner = owners.setdefault(gpu_id, req_id)
                    if previous_owner != req_id:
                        raise RuntimeError(
                            "OrbitFlow staging alias within a layer: "
                            f"layer={layer_idx}, gpu_block={gpu_id}, "
                            f"requests={previous_owner},{req_id}"
                        )
        self._load_events.clear()
        self._loaded_requests.clear()
        self._validated_layers.clear()
        for req_id, groups in request_blocks.items():
            for layer_idx in range(len(self._layer_names)):
                if not self._needs_cpu_arena(req_id, layer_idx):
                    continue
                layer_name = self._layer_names[layer_idx]
                region = self._region(layer_name)
                num_blocks = len(groups[layer_idx])
                key = (req_id, layer_name)
                current = self._cpu.get(key)
                if current is None and key in self._nvme:
                    current = self._get_cpu(key)
                if current is None or current.shape[0] < num_blocks:
                    block = region.blocks[0]
                    new_bytes = num_blocks * region.page_size_bytes
                    self._make_cpu_room(
                        max(
                            new_bytes - (current.nbytes if current is not None else 0),
                            0,
                        ),
                        exclude={key},
                    )
                    arena = torch.zeros(
                        (num_blocks, *block.shape),
                        dtype=block.dtype,
                        device="cpu",
                        pin_memory=True,
                    )
                    if current is not None:
                        arena[: current.shape[0]].copy_(current)
                    self._cpu[key] = arena
                    self._touch(key)

    def start_load_layer(
        self,
        layer_name: str,
        request_ids: tuple[str, ...] | None = None,
    ) -> None:
        layer_idx = self._layer_indices[layer_name]
        requested = self._active_request_ids if request_ids is None else request_ids
        loaded = self._loaded_requests.setdefault(layer_name, set())
        selected = tuple(
            req_id
            for req_id in requested
            if req_id not in loaded and self._needs_load(req_id, layer_idx)
        )
        if not selected:
            return
        stream = self._require_stream()
        region = self._region(layer_name)
        with torch.cuda.stream(stream):
            start = self._profiler.start_transfer(stream)
            num_bytes = 0
            segments: list[tuple[torch.Tensor, torch.Tensor]] = []
            for req_id in selected:
                groups = self._request_blocks[req_id]
                gpu_ids = groups[layer_idx]
                src = self._get_cpu((req_id, layer_name))
                gpu = region.blocks
                for logical_idx, gpu_id, count in self._transfer_runs(gpu_ids):
                    source = src.narrow(0, logical_idx, count)
                    target = gpu.narrow(0, gpu_id, count)
                    segments.append((source, target))
                    num_bytes += source.nbytes
            self._copy_segments(segments, is_store=False)
            self._profiler.end_transfer(start, stream, num_bytes, "h2d")
            event = torch.cuda.Event()
            event.record(stream)
        self._load_events.setdefault(layer_name, []).append(event)
        loaded.update(selected)

    def wait_for_layer(
        self,
        layer_name: str,
        request_ids: tuple[str, ...] | None = None,
    ) -> None:
        layer_idx = self._layer_indices[layer_name]
        compute_stream = torch.cuda.current_stream(
            self._region(layer_name).blocks.device
        )
        requested = self._active_request_ids if request_ids is None else request_ids
        self._executed_request_ids.update(requested)
        if not self._has_offloaded_request(layer_idx, request_ids):
            self._profiler.record_compute_start(layer_name, compute_stream)
            return
        self.start_load_layer(layer_name, request_ids)
        load_events = self._load_events.get(layer_name, ())
        for event in load_events:
            compute_stream.wait_event(event)
        self._profiler.record_compute_start(layer_name, compute_stream)
        loaded = self._loaded_requests.get(layer_name, set())
        self._completed_force_loads.update(
            (req_id, layer_idx)
            for req_id in requested
            if req_id in loaded and layer_idx in self._force_load_layers.get(req_id, ())
        )
        if self._validate_transfers:
            pending_validation = tuple(
                req_id
                for req_id in requested
                if self._needs_load(req_id, layer_idx)
                and (req_id, layer_name) not in self._validated_layers
            )
            if pending_validation:
                # Validation copies the GPU pages back to host immediately. A
                # stream wait only orders later compute-stream work; it does
                # not make an eager host read wait on the transfer stream on
                # every backend. Explicitly fence this debug-only path.
                for event in load_events:
                    event.synchronize()
                self._validate_layer(layer_name, layer_idx, pending_validation)
                self._validated_layers.update(
                    (req_id, layer_name) for req_id in pending_validation
                )

    def store_layer(
        self,
        layer_name: str,
        request_ids: tuple[str, ...] | None = None,
    ) -> None:
        layer_idx = self._layer_indices[layer_name]
        region = self._region(layer_name)
        compute_stream = torch.cuda.current_stream(region.blocks.device)
        self._profiler.record_compute_end(layer_name, compute_stream)
        requested = self._active_request_ids if request_ids is None else request_ids
        if not any(self._needs_store(req_id, layer_idx) for req_id in requested):
            return
        stream = self._require_stream()
        stream.wait_stream(compute_stream)
        with torch.cuda.stream(stream):
            start = self._profiler.start_transfer(stream)
            num_bytes = 0
            segments = []
            for req_id in requested:
                if layer_idx in self._resident_layers.get(
                    req_id, ()
                ) and layer_idx not in self._deposit_layers.get(req_id, ()):
                    continue
                groups = self._request_blocks[req_id]
                gpu_ids = groups[layer_idx]
                dst = self._get_cpu((req_id, layer_name))
                gpu = region.blocks
                block_start, block_end = self._store_block_range(
                    req_id, layer_idx, len(gpu_ids)
                )
                selected_ids = gpu_ids[block_start:block_end]
                for offset, gpu_id, count in self._transfer_runs(selected_ids):
                    logical_idx = block_start + offset
                    target = dst.narrow(0, logical_idx, count)
                    source = gpu.narrow(0, gpu_id, count)
                    segments.append((source, target))
                    num_bytes += target.nbytes
            self._copy_segments(segments, is_store=True)
            self._profiler.end_transfer(start, stream, num_bytes, "d2h")
        if self._validate_transfers and num_bytes:
            stream.synchronize()
            self._validate_store_layer(layer_name, layer_idx, requested)

    def release(self, request_id: str) -> None:
        nvme_items = [
            metadata for key, metadata in self._nvme.items() if key[0] == request_id
        ]
        if nvme_items:
            logger.info(
                "OrbitFlow releasing NVMe backing for %s: files=%d bytes=%d",
                request_id,
                len(nvme_items),
                sum(metadata[3] for metadata in nvme_items),
            )
        self._request_blocks.pop(request_id, None)
        self._resident_layers.pop(request_id, None)
        self._deposit_layers.pop(request_id, None)
        self._force_load_layers.pop(request_id, None)
        self._completed_force_loads = {
            item for item in self._completed_force_loads if item[0] != request_id
        }
        for key in [key for key in self._cpu if key[0] == request_id]:
            del self._cpu[key]
            self._last_access.pop(key, None)
        for key in [key for key in self._nvme if key[0] == request_id]:
            path, _, _, _ = self._nvme.pop(key)
            path.unlink(missing_ok=True)
            self._last_access.pop(key, None)

    def _require_stream(self) -> torch.cuda.Stream:
        if self._stream is None:
            raise RuntimeError("KV caches must be registered before execution")
        return self._stream

    def _has_offloaded_request(
        self,
        layer_idx: int,
        request_ids: tuple[str, ...] | None = None,
    ) -> bool:
        requested = self._active_request_ids if request_ids is None else request_ids
        return any(self._needs_load(req_id, layer_idx) for req_id in requested)

    def _needs_load(self, request_id: str, layer_idx: int) -> bool:
        return layer_idx not in self._resident_layers.get(
            request_id, ()
        ) or layer_idx in self._force_load_layers.get(request_id, ())

    def _needs_cpu_arena(self, request_id: str, layer_idx: int) -> bool:
        return (
            layer_idx not in self._resident_layers.get(request_id, ())
            or layer_idx in self._deposit_layers.get(request_id, ())
            or layer_idx in self._force_load_layers.get(request_id, ())
        )

    def _needs_store(self, request_id: str, layer_idx: int) -> bool:
        return layer_idx not in self._resident_layers.get(
            request_id, ()
        ) or layer_idx in self._deposit_layers.get(request_id, ())

    def _store_block_range(
        self, request_id: str, layer_idx: int, num_blocks: int
    ) -> tuple[int, int]:
        if layer_idx in self._deposit_layers.get(request_id, ()):
            return 0, num_blocks
        start, end = self._dirty_block_ranges.get(request_id, (0, num_blocks))
        return min(start, num_blocks), min(end, num_blocks)

    def _has_backing(self, request_id: str, layer_idx: int) -> bool:
        key = (request_id, self._layer_names[layer_idx])
        return key in self._cpu or key in self._nvme

    def _drop_backing(self, request_id: str, layer_idx: int) -> None:
        key = (request_id, self._layer_names[layer_idx])
        self._cpu.pop(key, None)
        metadata = self._nvme.pop(key, None)
        if metadata is not None:
            metadata[0].unlink(missing_ok=True)
        self._last_access.pop(key, None)

    def wait_for_pending_saves(self) -> None:
        if self._stream is not None:
            self._stream.synchronize()
        self._completed_deposit_transactions.update(
            (req_id, self._deposit_generations.get(req_id, 0))
            for req_id in self._deposit_layers
        )
        for req_id, layer_idx in self._completed_force_loads:
            if layer_idx in self._resident_layers.get(req_id, ()):
                self._drop_backing(req_id, layer_idx)
            remaining = set(self._force_load_layers.get(req_id, ()))
            remaining.discard(layer_idx)
            if remaining:
                self._force_load_layers[req_id] = frozenset(remaining)
            else:
                self._force_load_layers.pop(req_id, None)
        self._completed_force_loads.clear()

    def _validate_store_layer(
        self,
        layer_name: str,
        layer_idx: int,
        request_ids: tuple[str, ...],
    ) -> None:
        gpu = self._region(layer_name).blocks
        for req_id in request_ids:
            if not self._needs_store(req_id, layer_idx):
                continue
            expected_arena = self._get_cpu((req_id, layer_name))
            _, valid_end = self._dirty_block_ranges.get(
                req_id,
                (0, self._valid_prefix_blocks.get(req_id, 0)),
            )
            for logical_idx, gpu_id in enumerate(
                self._request_blocks[req_id][layer_idx][:valid_end]
            ):
                if not torch.equal(gpu[gpu_id].cpu(), expected_arena[logical_idx]):
                    raise RuntimeError(
                        "OrbitFlow store validation failed for "
                        f"request={req_id}, layer={layer_name}, "
                        f"logical_block={logical_idx}, gpu_block={gpu_id}"
                    )

    def take_completed_deposit_transactions(self) -> tuple[tuple[str, int], ...]:
        completed = tuple(sorted(self._completed_deposit_transactions))
        self._completed_deposit_transactions.clear()
        return completed

    def take_executed_resume_transactions(self) -> tuple[tuple[str, int], ...]:
        return tuple(
            sorted(
                (req_id, self._active_resume_generations[req_id])
                for req_id in self._executed_request_ids
                if req_id in self._active_resume_generations
            )
        )

    def take_executed_request_ids(self) -> tuple[str, ...]:
        executed = tuple(sorted(self._executed_request_ids))
        self._executed_request_ids.clear()
        return executed

    def _validate_layer(
        self,
        layer_name: str,
        layer_idx: int,
        request_ids: tuple[str, ...] | None = None,
    ) -> None:
        region = self._region(layer_name)
        requested = self._active_request_ids if request_ids is None else request_ids
        for req_id in requested:
            if not self._needs_load(req_id, layer_idx):
                continue
            validation_key = (req_id, layer_name)
            if validation_key in self._validated_layers:
                continue
            groups = self._request_blocks[req_id]
            expected_arena = self._get_cpu((req_id, layer_name))
            valid_blocks = self._valid_prefix_blocks.get(req_id, len(groups[layer_idx]))
            for logical_idx, gpu_id in enumerate(groups[layer_idx][:valid_blocks]):
                expected = expected_arena[logical_idx]
                actual = region.blocks[gpu_id]
                actual_cpu = actual.cpu()
                if not torch.equal(actual_cpu, expected):
                    mismatch = actual_cpu != expected
                    first = int(mismatch.flatten().nonzero()[0])
                    raise RuntimeError(
                        "OrbitFlow transfer validation failed for "
                        f"request={req_id}, layer={layer_name}, "
                        f"logical_block={logical_idx}, gpu_block={gpu_id}, "
                        f"expected_nonzero={int(expected.count_nonzero())}, "
                        f"actual_nonzero={int(actual_cpu.count_nonzero())}, "
                        f"first_expected={expected.flatten()[first].item()}, "
                        f"first_actual={actual_cpu.flatten()[first].item()}"
                    )

    def _region(self, layer_name: str) -> LayerKVRegion:
        try:
            return self._regions[layer_name]
        except KeyError as error:
            raise RuntimeError(
                f"KV cache region for {layer_name!r} is not registered"
            ) from error

    @staticmethod
    def _contiguous_runs(
        gpu_ids: tuple[int, ...],
    ) -> list[tuple[int, int, int]]:
        if not gpu_ids:
            return []
        runs = []
        logical_start = 0
        gpu_start = gpu_ids[0]
        for logical_idx in range(1, len(gpu_ids)):
            if gpu_ids[logical_idx] != gpu_ids[logical_idx - 1] + 1:
                runs.append((logical_start, gpu_start, logical_idx - logical_start))
                logical_start = logical_idx
                gpu_start = gpu_ids[logical_idx]
        runs.append((logical_start, gpu_start, len(gpu_ids) - logical_start))
        return runs

    def collect_profile(self) -> OrbitFlowProfile:
        return self._profiler.collect()

    def _transfer_runs(self, gpu_ids: tuple[int, ...]) -> list[tuple[int, int, int]]:
        if self._coalesce_transfers:
            return self._contiguous_runs(gpu_ids)
        return [(index, gpu_id, 1) for index, gpu_id in enumerate(gpu_ids)]

    def _copy_segments(
        self, segments: list[tuple[torch.Tensor, torch.Tensor]], *, is_store: bool
    ) -> None:
        """Submit contiguous segments as one vLLM batched DMA operation.

        KV layouts whose block axis is not physically contiguous retain the
        safe PyTorch copy fallback. Normal V1 HMA pages are contiguous, so all
        request runs for a layer reach ``swap_blocks_batch`` in one driver
        submission instead of one launch per run.
        """
        contiguous = []
        for source, target in segments:
            if source.is_contiguous() and target.is_contiguous():
                if source.nbytes != target.nbytes:
                    raise RuntimeError("OrbitFlow transfer segment size mismatch")
                contiguous.append((source, target))
            else:
                target.copy_(source, non_blocking=True)
        if not contiguous:
            return
        pointer_dtype = torch.uint64 if current_platform.is_xpu() else torch.int64
        direction = "d2h" if is_store else "h2d"
        src_ptrs, dst_ptrs, sizes = self._dma_descriptors(
            direction, len(contiguous), pointer_dtype
        )
        src_ptrs.numpy()[:] = [source.data_ptr() for source, _ in contiguous]
        dst_ptrs.numpy()[:] = [target.data_ptr() for _, target in contiguous]
        sizes.numpy()[:] = [source.nbytes for source, _ in contiguous]
        ops.swap_blocks_batch(
            src_ptrs,
            dst_ptrs,
            sizes,
            is_src_access_order_any=not is_store,
        )
        if direction not in self._batch_dma_logged:
            self._batch_dma_logged.add(direction)
            logger.info(
                "OrbitFlow batched DMA active direction=%s segments=%d bytes=%d",
                direction,
                len(contiguous),
                int(sizes.sum()),
            )

    def _dma_descriptors(
        self, direction: str, count: int, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        buffers = self._dma_descriptor_buffers.get(direction)
        if buffers is None or buffers[0].numel() < count or buffers[0].dtype != dtype:
            capacity = 1 << (count - 1).bit_length()
            buffers = (
                torch.empty(capacity, dtype=dtype, pin_memory=PIN_MEMORY),
                torch.empty(capacity, dtype=dtype, pin_memory=PIN_MEMORY),
                torch.empty(capacity, dtype=dtype, pin_memory=PIN_MEMORY),
            )
            self._dma_descriptor_buffers[direction] = buffers
        return buffers[0][:count], buffers[1][:count], buffers[2][:count]

    @property
    def cpu_bytes(self) -> int:
        return sum(tensor.nbytes for tensor in self._cpu.values())

    @property
    def nvme_used_bytes(self) -> int:
        return sum(metadata[3] for metadata in self._nvme.values())

    def _touch(self, key: tuple[str, str]) -> None:
        self._access_clock += 1
        self._last_access[key] = self._access_clock

    def _get_cpu(self, key: tuple[str, str]) -> torch.Tensor:
        tensor = self._cpu.get(key)
        if tensor is not None:
            self._touch(key)
            return tensor
        path, shape, dtype, num_bytes = self._nvme[key]
        self._make_cpu_room(num_bytes, exclude={key})
        tensor = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        mapped = torch.from_file(
            str(path), shared=False, size=tensor.numel(), dtype=dtype
        ).view(shape)
        tensor.copy_(mapped)
        self._cpu[key] = tensor
        self._touch(key)
        return tensor

    def _make_cpu_room(self, needed: int, *, exclude: set[tuple[str, str]]) -> None:
        if self._cpu_cache_bytes is None:
            return
        while self.cpu_bytes + needed > self._cpu_cache_bytes:
            candidates = [key for key in self._cpu if key not in exclude]
            if not candidates:
                if needed > self._cpu_cache_bytes and self._nvme_path is not None:
                    return
                raise MemoryError(
                    "OrbitFlow pinned CPU cache budget is too small for an arena"
                )
            victim = min(candidates, key=lambda key: self._last_access.get(key, 0))
            self._spill(victim)

    def _spill(self, key: tuple[str, str]) -> None:
        if self._nvme_path is None:
            raise MemoryError(
                "OrbitFlow pinned CPU cache is full and NVMe tier is disabled"
            )
        if self._stream is not None:
            self._stream.synchronize()
        tensor = self._cpu[key]
        num_bytes = tensor.nbytes
        existing = self._nvme.get(key)
        existing_bytes = existing[3] if existing is not None else 0
        if self.nvme_used_bytes - existing_bytes + num_bytes > self._nvme_bytes:
            raise MemoryError("OrbitFlow NVMe cache budget exceeded")
        digest = hashlib.sha256(f"{key[0]}\0{key[1]}".encode()).hexdigest()
        path = self._nvme_path / f"{digest}.kv"
        with path.open("wb") as file:
            file.truncate(num_bytes)
        mapped = torch.from_file(
            str(path),
            shared=True,
            size=tensor.numel(),
            dtype=tensor.dtype,
        ).view(tensor.shape)
        mapped.copy_(tensor)
        if hasattr(os, "sync"):
            del mapped
        self._nvme[key] = (path, tuple(tensor.shape), tensor.dtype, num_bytes)
        del self._cpu[key]
