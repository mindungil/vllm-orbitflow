# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from collections.abc import Iterable

from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.request import Request


class OutputPacingPolicy(ABC):
    """Optional EngineCore policy for delaying user-visible outputs."""

    @abstractmethod
    def register_request(self, request: Request) -> None:
        raise NotImplementedError

    @abstractmethod
    def abort_requests(self, request_ids: Iterable[str]) -> None:
        raise NotImplementedError

    @abstractmethod
    def process(
        self, outputs: dict[int, EngineCoreOutputs], now_s: float
    ) -> dict[int, EngineCoreOutputs]:
        raise NotImplementedError

    @abstractmethod
    def poll(self, now_s: float) -> dict[int, EngineCoreOutputs]:
        raise NotImplementedError

    @abstractmethod
    def token_counts(self) -> dict[str, int]:
        raise NotImplementedError

    @abstractmethod
    def has_pending(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def next_release_delay_s(self, now_s: float) -> float | None:
        raise NotImplementedError
