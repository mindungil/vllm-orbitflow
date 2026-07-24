# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from vllm.v1.orbitflow.types import BatchPlacement


@dataclass(frozen=True, slots=True)
class LayerTransferAction:
    layer_index: int
    request_ids: tuple[str, ...]


class OrbitFlowLayerPipeline:
    """Coordinates layer-granular loads and stores around attention execution.

    The callbacks deliberately operate on request IDs and a layer index rather
    than backend-specific tensors. This keeps the placement policy independent
    from the CPU/NVMe offloading implementation used by the connector.
    """

    def __init__(
        self,
        layer_names: Iterable[str],
        *,
        load: Callable[[LayerTransferAction], None],
        wait: Callable[[LayerTransferAction], None],
        store: Callable[[LayerTransferAction], None],
    ) -> None:
        names = tuple(layer_names)
        if not names:
            raise ValueError("layer_names must not be empty")
        if len(set(names)) != len(names):
            raise ValueError("layer_names must be unique")
        self._layer_names = names
        self._layer_indices = {name: i for i, name in enumerate(names)}
        self._load = load
        self._wait = wait
        self._store = store
        self._actions: tuple[LayerTransferAction, ...] = ()
        self._submitted: set[int] = set()
        self._completed: set[int] = set()
        self._loads_by_trigger: dict[
            int, tuple[LayerTransferAction, ...]
        ] = {}

    @property
    def layer_names(self) -> tuple[str, ...]:
        return self._layer_names

    def begin_batch(self, placement: BatchPlacement) -> None:
        request_layers = {
            request.request_id: frozenset(request.gpu_layers)
            for request in placement.requests
        }
        active_request_ids = tuple(request_layers)
        self._actions = tuple(
            LayerTransferAction(
                layer,
                active_request_ids,
            )
            for layer in range(len(self._layer_names))
        )
        self._submitted.clear()
        self._completed.clear()
        scheduled: dict[int, dict[int, list[str]]] = {}
        for request in placement.requests:
            resident = frozenset(request.gpu_layers)
            for target in range(len(self._layer_names)):
                if target in resident:
                    continue
                trigger = max(0, target - request.prefetch_distance)
                scheduled.setdefault(trigger, {}).setdefault(target, []).append(
                    request.request_id
                )
        self._loads_by_trigger = {
            trigger: tuple(
                LayerTransferAction(target, tuple(request_ids))
                for target, request_ids in sorted(actions.items())
            )
            for trigger, actions in scheduled.items()
        }
        self._submit_trigger(0)

    def wait_for_layer(self, layer_name: str) -> None:
        layer = self._layer_indices.get(layer_name)
        if layer is None:
            raise KeyError(f"unknown attention layer: {layer_name}")
        self._submit_trigger(layer)
        action = self._actions[layer]
        if action.request_ids and layer not in self._completed:
            self._wait(action)
            self._completed.add(layer)

    def store_layer(self, layer_name: str) -> None:
        layer = self._layer_indices.get(layer_name)
        if layer is None:
            raise KeyError(f"unknown attention layer: {layer_name}")
        action = self._actions[layer]
        if action.request_ids:
            self._store(action)

    def _submit_trigger(self, trigger: int) -> None:
        if trigger in self._submitted:
            return
        for action in self._loads_by_trigger.get(trigger, ()):
            self._load(action)
        self._submitted.add(trigger)
