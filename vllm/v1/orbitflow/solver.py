# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from vllm.v1.orbitflow.types import OrbitFlowConfig, RequestProfile


@dataclass(frozen=True, slots=True)
class SolverCandidate:
    gpu_layers: tuple[int, ...]
    offloaded: tuple[bool, ...]
    gpu_bytes: int
    prefetch_distance: int


SolverSelection = tuple[tuple[SolverCandidate, ...], float, int]
TokenTimeFn = Callable[[list[RequestProfile], tuple[SolverCandidate, ...]], float]
PlacementWindowFn = Callable[[list[RequestProfile], tuple[SolverCandidate, ...]], int]


@dataclass(frozen=True, slots=True)
class SolverProblem:
    config: OrbitFlowConfig
    profiles: list[RequestProfile]
    candidates: tuple[tuple[SolverCandidate, ...], ...]
    deadline: float
    token_time: TokenTimeFn
    placement_window: PlacementWindowFn


@dataclass(frozen=True, slots=True)
class SolverResult:
    selection: SolverSelection | None
    status: str


class SolverBackendUnavailable(RuntimeError):
    """The selected backend cannot run in the current environment."""

    def __init__(self, backend: str, status: str, detail: str):
        super().__init__(detail)
        self.backend = backend
        self.status = status


class SolverBackend(ABC):
    """OrbitFlow-internal interface for one placement solver backend."""

    name: str

    @abstractmethod
    def solve(self, problem: SolverProblem) -> SolverResult:
        raise NotImplementedError


@cache
def get_solver_backend(name: str) -> SolverBackend:
    from vllm.v1.orbitflow.solver_backends import (
        GurobiSolverBackend,
        HighsSolverBackend,
        SearchSolverBackend,
    )

    backends: dict[str, type[SolverBackend]] = {
        "gurobi": GurobiSolverBackend,
        "highs": HighsSolverBackend,
        "search": SearchSolverBackend,
    }
    try:
        backend_cls = backends[name]
    except KeyError as exc:
        raise ValueError(f"unknown OrbitFlow solver backend: {name}") from exc
    return backend_cls()


def get_solver_backend_order(configured_backend: str) -> tuple[SolverBackend, ...]:
    names = (
        ("gurobi", "highs", "search")
        if configured_backend == "auto"
        else (configured_backend,)
    )
    return tuple(get_solver_backend(name) for name in names)
