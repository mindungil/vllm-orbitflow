# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from vllm.v1.orbitflow.planner import OrbitFlowPlanner
from vllm.v1.orbitflow.types import (
    BatchPlacement,
    OrbitFlowConfig,
    PlacementReason,
    RequestProfile,
)


@dataclass(slots=True)
class _PendingPlan:
    future: Future[BatchPlacement]
    request_ids: frozenset[str]
    protected_request_ids: frozenset[str]
    available_gpu_bytes: int | None
    target_step: int


class OrbitFlowController:
    """Owns placement epochs and OrbitFlow replanning triggers."""

    def __init__(self, config: OrbitFlowConfig):
        self.config = config
        self.planner = OrbitFlowPlanner(config)
        self.placement: BatchPlacement | None = None
        self._epoch = 0
        self._request_ids: frozenset[str] = frozenset()
        self._protected_request_ids: frozenset[str] = frozenset()
        self._state_lock = threading.Lock()
        self._planner_events: list[dict[str, object]] = []
        self._trace_flushed = False
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="orbitflow-planner")
            if config.async_planning
            else None
        )
        self._pending: _PendingPlan | None = None

    def update(
        self,
        profiles: list[RequestProfile],
        *,
        step: int,
        actual_tbt_ms: float | None = None,
        available_gpu_bytes: int | None = None,
        protected_request_ids: frozenset[str] = frozenset(),
    ) -> BatchPlacement:
        if self._executor is not None:
            return self._update_async(
                profiles,
                step=step,
                actual_tbt_ms=actual_tbt_ms,
                available_gpu_bytes=available_gpu_bytes,
                protected_request_ids=protected_request_ids,
            )

        reason = self._replan_reason(
            profiles,
            step=step,
            actual_tbt_ms=actual_tbt_ms,
            available_gpu_bytes=available_gpu_bytes,
            protected_request_ids=protected_request_ids,
        )
        if reason is None:
            assert self.placement is not None
            return self.placement

        self.placement = self._solve(
            profiles,
            step=step,
            reason=reason,
            available_gpu_bytes=available_gpu_bytes,
            protected_request_ids=protected_request_ids,
        )
        self._commit_inputs(profiles, protected_request_ids)
        return self.placement

    def _solve(
        self,
        profiles: list[RequestProfile],
        *,
        step: int,
        reason: PlacementReason,
        available_gpu_bytes: int | None,
        protected_request_ids: frozenset[str],
    ) -> BatchPlacement:
        planner = self.planner
        if (
            available_gpu_bytes is not None
            and available_gpu_bytes != self.config.gpu_capacity_bytes
        ):
            planner = OrbitFlowPlanner(
                OrbitFlowConfig(
                    num_layers=self.config.num_layers,
                    gpu_capacity_bytes=available_gpu_bytes,
                    profile_mismatch_ratio=self.config.profile_mismatch_ratio,
                    max_slo_violations=self.config.max_slo_violations,
                    min_replan_interval_steps=self.config.min_replan_interval_steps,
                    solver_backend=self.config.solver_backend,
                    solver_timeout_ms=self.config.solver_timeout_ms,
                    max_plan_steps=self.config.max_plan_steps,
                    max_prefetch_distance=self.config.max_prefetch_distance,
                    uniform_prefetch_distance=(self.config.uniform_prefetch_distance),
                    async_planning=False,
                    planner_trace_path=None,
                )
            )

        with self._state_lock:
            self._epoch += 1
            epoch = self._epoch
        started_ns = time.perf_counter_ns()
        try:
            placement = planner.plan(
                profiles,
                epoch=epoch,
                step=step,
                reason=reason,
                protected_request_ids=protected_request_ids,
            )
        except BaseException as error:
            self._record_event(
                "solve",
                epoch=epoch,
                step=step,
                reason=reason.name,
                duration_ms=(time.perf_counter_ns() - started_ns) / 1_000_000,
                status="error",
                error_type=type(error).__name__,
            )
            raise
        self._record_event(
            "solve",
            epoch=epoch,
            step=step,
            reason=reason.name,
            duration_ms=(time.perf_counter_ns() - started_ns) / 1_000_000,
            status="ok",
        )
        return placement

    def _commit_inputs(
        self,
        profiles: list[RequestProfile],
        protected_request_ids: frozenset[str],
    ) -> None:
        self._request_ids = frozenset(profile.request_id for profile in profiles)
        self._protected_request_ids = protected_request_ids

    def _update_async(
        self,
        profiles: list[RequestProfile],
        *,
        step: int,
        actual_tbt_ms: float | None,
        available_gpu_bytes: int | None,
        protected_request_ids: frozenset[str],
    ) -> BatchPlacement:
        if self.placement is None:
            self.placement = self._solve(
                profiles,
                step=step,
                reason=PlacementReason.INITIAL,
                available_gpu_bytes=available_gpu_bytes,
                protected_request_ids=protected_request_ids,
            )
            self._commit_inputs(profiles, protected_request_ids)
            return self.placement

        self._consume_pending(
            profiles,
            step=step,
            available_gpu_bytes=available_gpu_bytes,
            protected_request_ids=protected_request_ids,
        )
        reason = self._replan_reason(
            profiles,
            step=step,
            actual_tbt_ms=actual_tbt_ms,
            available_gpu_bytes=available_gpu_bytes,
            protected_request_ids=protected_request_ids,
        )
        if reason is not None:
            self._submit_next(
                profiles,
                step=step,
                reason=reason,
                available_gpu_bytes=available_gpu_bytes,
                protected_request_ids=protected_request_ids,
            )
        elif step + 1 >= self.placement.expires_at_step:
            self._submit_next(
                profiles,
                step=step,
                reason=PlacementReason.EXPIRED,
                available_gpu_bytes=available_gpu_bytes,
                protected_request_ids=protected_request_ids,
            )
        return self._safe_current(profiles)

    def _submit_next(
        self,
        profiles: list[RequestProfile],
        *,
        step: int,
        reason: PlacementReason,
        available_gpu_bytes: int | None,
        protected_request_ids: frozenset[str],
    ) -> None:
        assert self._executor is not None
        request_ids = frozenset(profile.request_id for profile in profiles)
        signature = (
            request_ids,
            protected_request_ids,
            available_gpu_bytes,
            step + 1,
        )
        pending = self._pending
        if pending is not None:
            pending_signature = (
                pending.request_ids,
                pending.protected_request_ids,
                pending.available_gpu_bytes,
                pending.target_step,
            )
            if signature == pending_signature:
                return
            if not pending.future.cancel():
                return

        next_profiles = self._profiles_for_next_step(profiles)
        target_step = step + 1
        future = self._executor.submit(
            self._solve,
            next_profiles,
            step=target_step,
            reason=reason,
            available_gpu_bytes=available_gpu_bytes,
            protected_request_ids=protected_request_ids,
        )
        self._pending = _PendingPlan(
            future=future,
            request_ids=request_ids,
            protected_request_ids=protected_request_ids,
            available_gpu_bytes=available_gpu_bytes,
            target_step=target_step,
        )
        self._record_event(
            "submit",
            target_step=target_step,
            reason=reason.name,
            request_count=len(profiles),
        )

    def _consume_pending(
        self,
        profiles: list[RequestProfile],
        *,
        step: int,
        available_gpu_bytes: int | None,
        protected_request_ids: frozenset[str],
    ) -> None:
        pending = self._pending
        if pending is None:
            return
        request_ids = frozenset(profile.request_id for profile in profiles)
        compatible = (
            pending.request_ids == request_ids
            and pending.protected_request_ids == protected_request_ids
            and pending.available_gpu_bytes == available_gpu_bytes
        )
        if not compatible:
            if pending.future.cancel() or pending.future.done():
                self._record_event(
                    "stale",
                    target_step=pending.target_step,
                    request_count=len(pending.request_ids),
                )
                self._pending = None
            return
        if not pending.future.done() and step < pending.target_step:
            return
        wait_started_ns = time.perf_counter_ns()
        self.placement = pending.future.result()
        wait_ms = (time.perf_counter_ns() - wait_started_ns) / 1_000_000
        self._record_event(
            "consume",
            target_step=pending.target_step,
            wait_ms=wait_ms,
            blocked=wait_ms >= 0.01,
        )
        self._pending = None
        self._commit_inputs(profiles, protected_request_ids)

    def _safe_current(self, profiles: list[RequestProfile]) -> BatchPlacement:
        assert self.placement is not None
        current_ids = {profile.request_id for profile in profiles}
        planned_ids = {request.request_id for request in self.placement.requests}
        requests = tuple(
            request
            for request in self.placement.requests
            if request.request_id in current_ids
        )
        paused = tuple(
            dict.fromkeys(
                request_id
                for request_id in (
                    *self.placement.paused_request_ids,
                    *sorted(current_ids - planned_ids),
                )
                if request_id in current_ids
            )
        )
        return replace(self.placement, requests=requests, paused_request_ids=paused)

    @staticmethod
    def _profiles_for_next_step(
        profiles: list[RequestProfile],
    ) -> list[RequestProfile]:
        shifted = []
        for profile in profiles:
            next_bytes = int(
                math.ceil(profile.kv_bytes_per_layer + profile.kv_growth_bytes_per_step)
            )
            if profile.kv_bytes_per_layer:
                next_transfer_ms = (
                    profile.transfer_ms_per_layer
                    * next_bytes
                    / profile.kv_bytes_per_layer
                )
            else:
                next_transfer_ms = profile.transfer_ms_per_layer
            shifted.append(
                replace(
                    profile,
                    kv_bytes_per_layer=next_bytes,
                    transfer_ms_per_layer=next_transfer_ms,
                )
            )
        return shifted

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._flush_trace()

    def _record_event(self, event: str, **values: object) -> None:
        if self.config.planner_trace_path is None:
            return
        record = {
            "event": event,
            "monotonic_ns": time.perf_counter_ns(),
            "thread": threading.current_thread().name,
            **values,
        }
        with self._state_lock:
            self._planner_events.append(record)

    def _flush_trace(self) -> None:
        trace_path = self.config.planner_trace_path
        if trace_path is None or self._trace_flushed:
            return
        with self._state_lock:
            payload = {
                "schema_version": 1,
                "async_planning": self.config.async_planning,
                "events": list(self._planner_events),
            }
            self._trace_flushed = True
        path = Path(trace_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def _replan_reason(
        self,
        profiles: list[RequestProfile],
        *,
        step: int,
        actual_tbt_ms: float | None,
        available_gpu_bytes: int | None,
        protected_request_ids: frozenset[str],
    ) -> PlacementReason | None:
        if self.placement is None:
            return PlacementReason.INITIAL

        # Membership and physical-capacity changes affect which block-table
        # topology is valid, so they must never be delayed by the policy
        # stability interval.
        request_ids = frozenset(profile.request_id for profile in profiles)
        if request_ids != self._request_ids:
            return PlacementReason.BATCH_CHANGED
        if protected_request_ids != self._protected_request_ids:
            return PlacementReason.BATCH_CHANGED
        if available_gpu_bytes is not None and (
            available_gpu_bytes != self.config.gpu_capacity_bytes
        ):
            return PlacementReason.CAPACITY_CHANGED

        if (
            step - self.placement.created_at_step
            < self.config.min_replan_interval_steps
        ):
            return None
        if actual_tbt_ms is not None:
            predicted = max(
                (request.predicted_tbt_ms for request in self.placement.requests),
                default=0.0,
            )
            mismatch = abs(actual_tbt_ms - predicted) / max(predicted, 1e-6)
            if mismatch > self.config.profile_mismatch_ratio:
                return PlacementReason.PROFILE_MISMATCH
        if step >= self.placement.expires_at_step:
            return PlacementReason.EXPIRED
        return None
