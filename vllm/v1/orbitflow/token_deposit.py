# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass

from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
from vllm.v1.engine.output_pacing import OutputPacingPolicy
from vllm.v1.request import Request


@dataclass
class _DepositedOutput:
    client_index: int
    output: EngineCoreOutput
    num_tokens: int


class OrbitFlowTokenDeposit(OutputPacingPolicy):
    """Pace engine outputs while decode continues ahead of the client.

    Produced tokens are held in a per-request FIFO and released at the
    request's TBT SLO.  The queued-token count is also the slack consumed by
    OrbitFlow's placement planner.  This class never sleeps; callers poll it
    with a monotonic timestamp so it can be used by both in-process and
    multiprocessing engine loops.
    """

    def __init__(
        self, slo_ratio: float = 1.0, default_tbt_slo_ms: float = 100.0
    ) -> None:
        if slo_ratio <= 0:
            raise ValueError("token_deposit_slo_ratio must be positive")
        if default_tbt_slo_ms <= 0:
            raise ValueError("default_tbt_slo_ms must be positive")
        self._slo_ratio = slo_ratio
        self._default_tbt_slo_ms = default_tbt_slo_ms
        self._interval_s: dict[str, float] = {}
        self._last_release_s: dict[str, float] = {}
        self._queues: dict[str, deque[_DepositedOutput]] = {}
        self._queued_tokens: defaultdict[str, int] = defaultdict(int)
        self._finished: defaultdict[int, set[str]] = defaultdict(set)
        self._request_finished: set[str] = set()

    def register(self, request_id: str, tbt_slo_ms: float) -> None:
        if tbt_slo_ms <= 0:
            raise ValueError("orbitflow_tbt_slo_ms must be positive")
        self._interval_s[request_id] = tbt_slo_ms * self._slo_ratio / 1000.0
        self._queues.setdefault(request_id, deque())
        self._queued_tokens[request_id] = 0

    def register_request(self, request: Request) -> None:
        params = request.kv_transfer_params or {}
        self.register(
            request.request_id,
            float(params.get("orbitflow_tbt_slo_ms", self._default_tbt_slo_ms)),
        )

    def abort(self, request_ids: list[str]) -> None:
        for request_id in request_ids:
            self._interval_s.pop(request_id, None)
            self._last_release_s.pop(request_id, None)
            self._queues.pop(request_id, None)
            self._queued_tokens.pop(request_id, None)
            self._request_finished.discard(request_id)
            for finished in self._finished.values():
                finished.discard(request_id)

    def abort_requests(self, request_ids: Iterable[str]) -> None:
        self.abort(list(request_ids))

    def process(
        self,
        outputs: dict[int, EngineCoreOutputs],
        now_s: float,
    ) -> dict[int, EngineCoreOutputs]:
        """Deposit new outputs and append all outputs due at ``now_s``."""
        # An empty deposit cannot bank emission credit. This matches the
        # original DelaySimulator, which refreshes its clock while empty.
        for request_id, queue in self._queues.items():
            if not queue:
                self._last_release_s[request_id] = now_s
        for client_index, batch in outputs.items():
            immediate = []
            for output in batch.outputs:
                request_queue = self._queues.get(output.request_id)
                if request_queue is None:
                    immediate.append(output)
                    continue
                num_tokens = len(output.new_token_ids)
                if num_tokens or request_queue or output.finished:
                    request_queue.append(
                        _DepositedOutput(client_index, output, num_tokens)
                    )
                    self._queued_tokens[output.request_id] += num_tokens
                    self._last_release_s.setdefault(output.request_id, now_s)
                    if output.finished:
                        self._request_finished.add(output.request_id)
                else:
                    immediate.append(output)
            batch.outputs = immediate

            if batch.finished_requests:
                immediate_finished = set()
                for request_id in batch.finished_requests:
                    self._request_finished.add(request_id)
                    if self._queues.get(request_id):
                        self._finished[client_index].add(request_id)
                    else:
                        immediate_finished.add(request_id)
                        self._drop_request(request_id)
                batch.finished_requests = immediate_finished or None

        self._poll_into(outputs, now_s)
        return outputs

    def poll(self, now_s: float) -> dict[int, EngineCoreOutputs]:
        outputs: dict[int, EngineCoreOutputs] = {}
        self._poll_into(outputs, now_s)
        return outputs

    def _poll_into(
        self,
        outputs: dict[int, EngineCoreOutputs],
        now_s: float,
    ) -> None:
        for request_id, queue in tuple(self._queues.items()):
            if not queue:
                continue
            interval_s = self._interval_s[request_id]
            last_release_s = self._last_release_s[request_id]
            # Pace tokens only while generation is active. OrbitFlow's
            # DelaySimulator releases the remaining deposit as one final
            # FIFO-ordered burst once generation completes.
            if request_id in self._request_finished:
                available = self._queued_tokens[request_id]
            else:
                available = math.floor(
                    max(0.0, now_s - last_release_s) / interval_s + 1e-9
                )

            while queue:
                pending = queue[0]
                # Metadata-only/final outputs preserve FIFO ordering but do
                # not consume a token emission slot.
                if pending.num_tokens > available and pending.num_tokens:
                    break
                queue.popleft()
                batch = outputs.setdefault(pending.client_index, EngineCoreOutputs())
                batch.outputs.append(pending.output)
                if pending.num_tokens:
                    available -= pending.num_tokens
                    self._queued_tokens[request_id] -= pending.num_tokens
                    last_release_s += pending.num_tokens * interval_s

            self._last_release_s[request_id] = last_release_s
            if queue:
                continue

            if request_id not in self._request_finished:
                self._last_release_s[request_id] = now_s
                continue

            self._last_release_s.pop(request_id, None)
            self._drop_request(request_id)
            for client_index, finished in tuple(self._finished.items()):
                if request_id in finished:
                    batch = outputs.setdefault(client_index, EngineCoreOutputs())
                    if batch.finished_requests is None:
                        batch.finished_requests = set()
                    batch.finished_requests.add(request_id)
                    finished.remove(request_id)

    def _drop_request(self, request_id: str) -> None:
        self._last_release_s.pop(request_id, None)
        self._interval_s.pop(request_id, None)
        self._queues.pop(request_id, None)
        self._queued_tokens.pop(request_id, None)
        self._request_finished.discard(request_id)

    def token_counts(self) -> dict[str, int]:
        return dict(self._queued_tokens)

    def has_pending(self) -> bool:
        return any(self._queues.values())

    def next_release_delay_s(self, now_s: float) -> float | None:
        delays = [
            max(
                0.0,
                self._last_release_s[request_id] + self._interval_s[request_id] - now_s,
            )
            for request_id, queue in self._queues.items()
            if queue
        ]
        return min(delays, default=None)
