# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import time

from vllm.v1.orbitflow.solver import (
    SolverBackendUnavailable,
    SolverCandidate,
    SolverProblem,
    get_solver_backend_order,
)
from vllm.v1.orbitflow.types import (
    BatchPlacement,
    OrbitFlowConfig,
    PlacementReason,
    RequestPlacement,
    RequestProfile,
)

_Candidate = SolverCandidate


class OrbitFlowPlanner:
    """Paper-style request-wise offload-distance MILP planner."""

    def __init__(self, config: OrbitFlowConfig):
        self.config = config
        self._last_solver_backend: str | None = None
        self._last_solver_status: str | None = None
        self._solver_attempts: list[tuple[str, str]] = []

    def plan(
        self,
        profiles: list[RequestProfile],
        *,
        epoch: int,
        step: int,
        reason: PlacementReason,
        protected_request_ids: frozenset[str] = frozenset(),
    ) -> BatchPlacement:
        self._last_solver_backend = None
        self._last_solver_status = None
        self._solver_attempts = []
        if len({profile.request_id for profile in profiles}) != len(profiles):
            raise ValueError("request ids must be unique")

        policy = self.config.planning_policy
        if policy == "deepspeed":
            return self._fixed_plan(
                profiles,
                epoch=epoch,
                step=step,
                reason=reason,
                all_cpu=True,
                # Every layer is offloaded, so one shared staging assignment
                # must be loaded only after the previous layer has consumed it.
                prefetch_distance=0,
                protected_request_ids=protected_request_ids,
            )
        if policy == "flexgen":
            return self._fixed_plan(
                profiles,
                epoch=epoch,
                step=step,
                reason=reason,
                all_cpu=False,
                prefetch_distance=self.config.fixed_prefetch_distance,
                protected_request_ids=protected_request_ids,
            )
        if policy in {"flexgen_plus", "dynamic_heuristic"}:
            return self._greedy_uniform_plan(
                profiles,
                epoch=epoch,
                step=step,
                reason=reason,
                expires_after_one_step=policy == "dynamic_heuristic",
                protected_request_ids=protected_request_ids,
            )

        active = list(profiles)
        paused: list[str] = []
        deferred: list[str] = []
        accepted_backend: str | None = None
        accepted_status: str | None = None

        def remember_accepted(selection):
            nonlocal accepted_backend, accepted_status
            if selection is not None:
                accepted_backend = self._last_solver_backend
                accepted_status = self._last_solver_status
            return selection

        # The timeout is a budget for one complete planning decision, not for
        # every internal admission/pause probe.  Reusing it below prevents an
        # O(batch_size * timeout) scheduler stall when a solver cannot finish.
        deadline = time.perf_counter() + self.config.solver_timeout_ms / 1000
        selected = remember_accepted(self._select(active, deadline=deadline))
        unknown_protected = protected_request_ids.difference(
            profile.request_id for profile in profiles
        )
        if unknown_protected:
            raise ValueError(
                "protected request ids must have matching profiles: "
                f"{sorted(unknown_protected)}"
            )

        allow_pause_resume = policy == "orbitflow" and self.config.enable_pause_resume
        if selected is None and not allow_pause_resume:
            capacity_selection = self._select_capacity_only(active, deadline=deadline)
            if capacity_selection is not None:
                # No-Pause treatments still execute a capacity-feasible batch
                # when its predicted TBT misses the SLO; that miss belongs in
                # attainment, not admission control.
                selected = remember_accepted(capacity_selection)
        if selected is None and not allow_pause_resume:
            # A no-Pause treatment may delay *new admission*, but must never
            # remove a request that already owns V1 KV blocks. Build the
            # largest FIFO-admissible batch around those protected requests.
            active = [
                profile
                for profile in profiles
                if profile.request_id in protected_request_ids
            ]
            selected = remember_accepted(self._select(active, deadline=deadline))
            if selected is None and active:
                selected = remember_accepted(
                    self._select_capacity_only(active, deadline=deadline)
                )
            if selected is None and active:
                raise MemoryError(
                    "active no-Pause requests cannot fit the configured planner "
                    "capacity"
                )
            for profile in profiles:
                if profile.request_id in protected_request_ids:
                    continue
                proposed = [*active, profile]
                proposed_selection = self._select(proposed, deadline=deadline)
                if proposed_selection is None:
                    # A no-Pause treatment admits by physical feasibility even
                    # when its SLO is infeasible.  Apply that rule consistently
                    # to incremental admission, not only to an empty batch.
                    proposed_selection = self._select_capacity_only(
                        proposed, deadline=deadline
                    )
                if proposed_selection is None:
                    deferred.append(profile.request_id)
                else:
                    active = proposed
                    selected = remember_accepted(proposed_selection)
        while selected is None and len(active) > 1 and allow_pause_resume:
            pausable = [
                profile
                for profile in active
                if profile.request_id not in protected_request_ids
            ]
            if not pausable:
                break
            victim = max(
                pausable,
                key=lambda profile: (
                    profile.kv_bytes_per_layer,
                    profile.transfer_ms_per_layer,
                    profile.request_id,
                ),
            )
            active.remove(victim)
            paused.append(victim.request_id)
            selected = remember_accepted(self._select(active, deadline=deadline))
        if selected is None and active:
            # As in OrbitFlow V0's distn_single fallback, never pause the
            # final runnable request solely because its TBT SLO is infeasible.
            # Otherwise no new profile or token can arrive to unblock it.
            selected = remember_accepted(
                self._select_capacity_only(active, deadline=deadline)
            )
        if selected is None and active:
            raise MemoryError(
                "runnable OrbitFlow requests cannot fit the configured planner capacity"
            )

        choices, token_time, window = selected or ((), 0.0, 1)
        self._last_solver_backend = accepted_backend
        self._last_solver_status = accepted_status
        placements = tuple(
            RequestPlacement(
                request_id=profile.request_id,
                gpu_layers=candidate.gpu_layers,
                predicted_tbt_ms=token_time,
                gpu_bytes=candidate.gpu_bytes,
                violates_slo=max(0.0, token_time - profile.deposit_ms)
                > profile.tbt_slo_ms,
                prefetch_distance=candidate.prefetch_distance,
            )
            for profile, candidate in zip(active, choices, strict=True)
        )
        return BatchPlacement(
            epoch=epoch,
            created_at_step=step,
            expires_at_step=step + window,
            reason=reason,
            requests=placements,
            paused_request_ids=tuple(paused),
            admission_deferred_request_ids=tuple(deferred),
            solver_backend=self._last_solver_backend,
            solver_status=self._last_solver_status,
            solver_attempts=tuple(self._solver_attempts),
        )

    def _fixed_plan(
        self,
        profiles: list[RequestProfile],
        *,
        epoch: int,
        step: int,
        reason: PlacementReason,
        all_cpu: bool,
        prefetch_distance: int,
        protected_request_ids: frozenset[str],
    ) -> BatchPlacement:
        def choices_for(
            candidates_profiles: list[RequestProfile],
        ) -> tuple[_Candidate, ...]:
            if all_cpu:
                offloaded = (True,) * self.config.num_layers
                return tuple(
                    _Candidate((), offloaded, 0, prefetch_distance)
                    for _ in candidates_profiles
                )
            return tuple(
                self._candidate_for_distance(profile, prefetch_distance)
                for profile in candidates_profiles
            )

        active = [
            profile
            for profile in profiles
            if profile.request_id in protected_request_ids
        ]
        choices = choices_for(active)
        if sum(choice.gpu_bytes for choice in choices) > self.config.gpu_capacity_bytes:
            raise MemoryError(
                "active requests exceed the fixed baseline's declared peak-batch "
                "GPU KV capacity"
            )
        deferred: list[str] = []
        for profile in profiles:
            if profile.request_id in protected_request_ids:
                continue
            proposed = [*active, profile]
            proposed_choices = choices_for(proposed)
            if sum(choice.gpu_bytes for choice in proposed_choices) > (
                self.config.gpu_capacity_bytes
            ):
                deferred.append(profile.request_id)
            else:
                active = proposed
                choices = proposed_choices
        token_time = self._token_time(active, choices) if active else 0.0
        return BatchPlacement(
            epoch=epoch,
            created_at_step=step,
            expires_at_step=self.config.max_plan_steps + step,
            reason=reason,
            requests=tuple(
                RequestPlacement(
                    request_id=profile.request_id,
                    gpu_layers=choice.gpu_layers,
                    predicted_tbt_ms=token_time,
                    gpu_bytes=choice.gpu_bytes,
                    violates_slo=token_time > profile.tbt_slo_ms,
                    prefetch_distance=choice.prefetch_distance,
                )
                for profile, choice in zip(active, choices, strict=True)
            ),
            admission_deferred_request_ids=tuple(deferred),
        )

    def _greedy_uniform_plan(
        self,
        profiles: list[RequestProfile],
        *,
        epoch: int,
        step: int,
        reason: PlacementReason,
        expires_after_one_step: bool,
        protected_request_ids: frozenset[str],
    ) -> BatchPlacement:
        def choose(
            candidates_profiles: list[RequestProfile],
        ) -> tuple[_Candidate, ...] | None:
            if not candidates_profiles:
                return ()
            feasible: list[tuple[_Candidate, ...]] = []
            max_distance = self.config.num_layers
            if self.config.max_prefetch_distance is not None:
                max_distance = min(max_distance, self.config.max_prefetch_distance)
            for distance in range(1, max_distance + 1):
                candidate_set = tuple(
                    self._candidate_for_distance(profile, distance)
                    for profile in candidates_profiles
                )
                if sum(item.gpu_bytes for item in candidate_set) <= (
                    self.config.gpu_capacity_bytes
                ):
                    feasible.append(candidate_set)
            if not feasible:
                return None
            # This is the paper artifact's DistNSingle heuristic: minimize
            # uniformly offloaded layers, then communication/token time.
            return min(
                feasible,
                key=lambda value: (
                    sum(sum(item.offloaded) for item in value),
                    self._token_time(candidates_profiles, value),
                ),
            )

        active = [
            profile
            for profile in profiles
            if profile.request_id in protected_request_ids
        ]
        deferred: list[str] = []
        choices = choose(active)
        if choices is None:
            raise MemoryError(
                "active baseline requests exceed the configured GPU KV capacity"
            )
        for profile in profiles:
            if profile.request_id in protected_request_ids:
                continue
            proposed = [*active, profile]
            proposed_choices = choose(proposed)
            if proposed_choices is None:
                deferred.append(profile.request_id)
            else:
                active = proposed
                choices = proposed_choices

        token_time = self._token_time(active, choices) if active else 0.0
        return BatchPlacement(
            epoch=epoch,
            created_at_step=step,
            expires_at_step=step
            + (1 if expires_after_one_step else self.config.max_plan_steps),
            reason=reason,
            requests=tuple(
                RequestPlacement(
                    request_id=profile.request_id,
                    gpu_layers=choice.gpu_layers,
                    predicted_tbt_ms=token_time,
                    gpu_bytes=choice.gpu_bytes,
                    violates_slo=token_time > profile.tbt_slo_ms,
                    prefetch_distance=choice.prefetch_distance,
                )
                for profile, choice in zip(active, choices, strict=True)
            ),
            admission_deferred_request_ids=tuple(deferred),
        )

    def _select_capacity_only(
        self,
        profiles: list[RequestProfile],
        *,
        deadline: float | None = None,
    ) -> tuple[tuple[_Candidate, ...], float, int] | None:
        if not profiles:
            return (), 0.0, 1
        candidates = tuple(self._candidates(profile) for profile in profiles)
        # Seed the bounded search with the minimum-residence combination. If
        # that cannot fit, no other candidate tuple can fit either.
        minimum_residence = tuple(options[-1] for options in candidates)
        minimum_bytes = sum(item.gpu_bytes for item in minimum_residence)
        minimum_growth = sum(
            len(candidate.gpu_layers) * profile.kv_growth_bytes_per_step
            for profile, candidate in zip(profiles, minimum_residence, strict=True)
        )
        if minimum_bytes + minimum_growth > self.config.gpu_capacity_bytes:
            self._last_solver_backend = "capacity_fallback"
            self._last_solver_status = "infeasible"
            self._solver_attempts.append(
                (self._last_solver_backend, self._last_solver_status)
            )
            return None
        if deadline is None:
            deadline = time.perf_counter() + self.config.solver_timeout_ms / 1000
        chosen = minimum_residence
        best = (
            self._token_time(profiles, chosen),
            sum(candidate.gpu_bytes for candidate in chosen),
        )
        timed_out = False
        for proposed in itertools.product(*candidates):
            if time.perf_counter() >= deadline:
                timed_out = True
                break
            gpu_bytes = sum(candidate.gpu_bytes for candidate in proposed)
            growth = sum(
                len(candidate.gpu_layers) * profile.kv_growth_bytes_per_step
                for profile, candidate in zip(profiles, proposed, strict=True)
            )
            if gpu_bytes + growth > self.config.gpu_capacity_bytes:
                continue
            if (
                self.config.uniform_prefetch_distance
                and len(
                    {
                        candidate.prefetch_distance
                        for candidate in proposed
                        if any(candidate.offloaded)
                    }
                )
                > 1
            ):
                continue
            score = (self._token_time(profiles, proposed), gpu_bytes)
            if score < best:
                chosen = proposed
                best = score
        self._last_solver_backend = "capacity_fallback"
        self._last_solver_status = (
            "deadline_incumbent" if timed_out else "exhaustive_optimal"
        )
        self._solver_attempts.append(
            (self._last_solver_backend, self._last_solver_status)
        )
        return (
            chosen,
            best[0],
            self._placement_window(profiles, chosen),
        )

    def _select(
        self,
        profiles: list[RequestProfile],
        *,
        deadline: float | None = None,
    ) -> tuple[tuple[_Candidate, ...], float, int] | None:
        if not profiles:
            # Preserve explicit provenance for the terminal empty-batch plan.
            # No optimizer is invoked, so recording the configured backend as
            # successful would be misleading.
            self._last_solver_backend = "no_op"
            self._last_solver_status = "empty_batch"
            self._solver_attempts.append(
                (self._last_solver_backend, self._last_solver_status)
            )
            return (), 0.0, 1
        if deadline is None:
            deadline = time.perf_counter() + self.config.solver_timeout_ms / 1000
        candidates = tuple(self._candidates(profile) for profile in profiles)
        problem = SolverProblem(
            config=self.config,
            profiles=profiles,
            candidates=candidates,
            deadline=deadline,
            token_time=self._token_time,
            placement_window=self._placement_window,
        )
        for backend in get_solver_backend_order(self.config.solver_backend):
            try:
                outcome = backend.solve(problem)
            except SolverBackendUnavailable as exc:
                self._solver_attempts.append((backend.name, exc.status))
                if self.config.solver_backend != "auto":
                    raise RuntimeError(str(exc)) from exc
                continue
            self._solver_attempts.append((backend.name, outcome.status))
            self._last_solver_status = outcome.status
            if outcome.selection is not None:
                self._last_solver_backend = backend.name
                return outcome.selection
        return None

    def _token_time(
        self,
        profiles: list[RequestProfile],
        chosen: tuple[_Candidate, ...],
    ) -> float:
        layers = self.config.num_layers
        compute_per_layer = max(p.compute_ms for p in profiles) / layers
        pending: list[list[float]] = []
        stalls = 0.0
        for layer in range(layers):
            for profile, candidate in zip(profiles, chosen, strict=True):
                for target, offloaded in enumerate(candidate.offloaded):
                    if not offloaded:
                        continue
                    release = max(0, target - candidate.prefetch_distance)
                    if release == layer:
                        pending.append([float(target), profile.transfer_ms_per_layer])
            pending.sort(key=lambda job: job[0])
            # The paper charges all communication in the first layer as
            # exposed stall; overlap starts with the second layer.
            budget = 0.0 if layer == 0 else compute_per_layer
            while pending and budget > 0:
                copied = min(pending[0][1], budget)
                pending[0][1] -= copied
                budget -= copied
                if pending[0][1] <= 1e-12:
                    pending.pop(0)
            due = sum(job[1] for job in pending if job[0] <= layer)
            if due > 0:
                stalls += due
                pending = [job for job in pending if job[0] > layer]
        return compute_per_layer * layers + stalls

    def _candidates(self, profile: RequestProfile) -> tuple[_Candidate, ...]:
        layers = self.config.num_layers
        by_offload_count: dict[int, _Candidate] = {}
        # The paper's distance domain starts at one: every offloaded layer
        # must be issued at least one layer before it is consumed.  A stride
        # of one would mean distance zero and offload every layer, leaving no
        # compute window in which to overlap any H2D transfer.
        for stride in range(2, layers + 2):
            offloaded = tuple(
                (layer + 1) % stride == 0 and stride <= layers
                for layer in range(layers)
            )
            gpu_layers = tuple(
                layer
                for layer, is_offloaded in enumerate(offloaded)
                if not is_offloaded
            )
            candidate = _Candidate(
                gpu_layers=gpu_layers,
                offloaded=offloaded,
                gpu_bytes=len(gpu_layers) * profile.kv_bytes_per_layer,
                prefetch_distance=(stride - 1 if any(offloaded) else 0),
            )
            if (
                any(offloaded)
                and self.config.max_prefetch_distance is not None
                and candidate.prefetch_distance > self.config.max_prefetch_distance
            ):
                continue
            # The widest stride is the paper's representative for a given
            # offload count and provides the largest overlap window.
            by_offload_count[layers - len(gpu_layers)] = candidate
        return tuple(by_offload_count[count] for count in sorted(by_offload_count))

    def _candidate_for_distance(
        self, profile: RequestProfile, distance: int
    ) -> _Candidate:
        stride = distance + 1
        layers = self.config.num_layers
        offloaded = tuple((layer + 1) % stride == 0 for layer in range(layers))
        gpu_layers = tuple(
            layer for layer, is_offloaded in enumerate(offloaded) if not is_offloaded
        )
        return _Candidate(
            gpu_layers=gpu_layers,
            offloaded=offloaded,
            gpu_bytes=len(gpu_layers) * profile.kv_bytes_per_layer,
            prefetch_distance=distance,
        )

    def _placement_window(
        self,
        profiles: list[RequestProfile],
        chosen: tuple[_Candidate, ...],
    ) -> int:
        headroom = self.config.gpu_capacity_bytes - sum(
            candidate.gpu_bytes for candidate in chosen
        )
        growth = sum(
            len(candidate.gpu_layers) * profile.kv_growth_bytes_per_step
            for profile, candidate in zip(profiles, chosen, strict=True)
        )
        if growth <= 0:
            return self.config.max_plan_steps
        return max(
            min(
                int(headroom // growth),
                self.config.max_plan_steps,
            ),
            1,
        )
