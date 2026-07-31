# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import time
from dataclasses import dataclass

from vllm.v1.orbitflow.types import (
    BatchPlacement,
    OrbitFlowConfig,
    PlacementReason,
    RequestPlacement,
    RequestProfile,
)


@dataclass(frozen=True, slots=True)
class _Candidate:
    gpu_layers: tuple[int, ...]
    offloaded: tuple[bool, ...]
    gpu_bytes: int
    prefetch_distance: int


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
                prefetch_distance=1,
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
        # O(batch_size * timeout) scheduler stall when Gurobi is unavailable.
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
        if self.config.solver_backend in {"auto", "gurobi"}:
            self._last_solver_status = None
            result = self._select_gurobi(profiles, candidates, deadline=deadline)
            self._solver_attempts.append(
                ("gurobi", self._last_solver_status or "unavailable")
            )
            if result is not None:
                self._last_solver_backend = "gurobi"
                return result
            if self.config.solver_backend == "gurobi":
                return None
        if self.config.solver_backend == "highs":
            self._last_solver_status = None
            result = self._select_highs(profiles, candidates, deadline=deadline)
            self._solver_attempts.append(
                ("highs", self._last_solver_status or "unavailable")
            )
            if result is not None:
                self._last_solver_backend = "highs"
                return result
            return None
        self._last_solver_status = None
        result = self._select_search(profiles, candidates, deadline=deadline)
        self._solver_attempts.append(
            ("search", self._last_solver_status or "unavailable")
        )
        if result is not None:
            self._last_solver_backend = "search"
        return result

    def _select_gurobi(
        self,
        profiles: list[RequestProfile],
        candidates: tuple[tuple[_Candidate, ...], ...],
        *,
        deadline: float | None = None,
    ) -> tuple[tuple[_Candidate, ...], float, int] | None:
        try:
            import gurobipy as gp
            from gurobipy import GRB
        except ImportError:
            self._last_solver_status = "unavailable"
            return None

        if deadline is None:
            deadline = time.perf_counter() + self.config.solver_timeout_ms / 1000
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return None
        try:
            model = gp.Model("orbitflow_v1")
            model.Params.OutputFlag = 0
            x = {
                (r, c): model.addVar(vtype=GRB.BINARY, name=f"x_{r}_{c}")
                for r, options in enumerate(candidates)
                for c in range(len(options))
            }
            for r, options in enumerate(candidates):
                model.addConstr(gp.quicksum(x[r, c] for c in range(len(options))) == 1)
            if self.config.uniform_prefetch_distance:
                distances = sorted(
                    {
                        candidate.prefetch_distance
                        for options in candidates
                        for candidate in options
                        if any(candidate.offloaded)
                    }
                )
                selected_distance = {
                    distance: model.addVar(
                        vtype=GRB.BINARY,
                        name=f"uniform_distance_{distance}",
                    )
                    for distance in distances
                }
                if selected_distance:
                    model.addConstr(gp.quicksum(selected_distance.values()) == 1)
                for r, options in enumerate(candidates):
                    for c, candidate in enumerate(options):
                        if any(candidate.offloaded):
                            model.addConstr(
                                x[r, c]
                                <= selected_distance[candidate.prefetch_distance]
                            )
            model.addConstr(
                gp.quicksum(
                    x[r, c] * candidate.gpu_bytes
                    for r, options in enumerate(candidates)
                    for c, candidate in enumerate(options)
                )
                <= self.config.gpu_capacity_bytes
            )
            window = model.addVar(
                lb=1,
                ub=self.config.max_plan_steps,
                vtype=GRB.INTEGER,
                name="decode_window",
            )
            selected_window = {}
            for r, options in enumerate(candidates):
                for c in range(len(options)):
                    value = model.addVar(
                        lb=0,
                        ub=self.config.max_plan_steps,
                        name=f"selected_window_{r}_{c}",
                    )
                    selected_window[r, c] = value
                    model.addConstr(value <= window)
                    model.addConstr(value <= self.config.max_plan_steps * x[r, c])
                    model.addConstr(
                        value >= window - self.config.max_plan_steps * (1 - x[r, c])
                    )
            model.addConstr(
                gp.quicksum(
                    x[r, c] * candidate.gpu_bytes
                    + selected_window[r, c]
                    * len(candidate.gpu_layers)
                    * profiles[r].kv_growth_bytes_per_step
                    for r, options in enumerate(candidates)
                    for c, candidate in enumerate(options)
                )
                <= self.config.gpu_capacity_bytes
            )

            layers = self.config.num_layers
            compute_per_layer = max(p.compute_ms for p in profiles) / layers
            stalls = model.addVars(layers, lb=0.0, name="stall")
            transfer = model.addVars(len(profiles), layers, lb=0.0, name="transfer")
            for r, options in enumerate(candidates):
                profile = profiles[r]
                for layer in range(layers):
                    cumulative = gp.quicksum(
                        transfer[r, current] for current in range(layer + 1)
                    )
                    due = gp.quicksum(
                        x[r, c] * profile.transfer_ms_per_layer
                        for c, candidate in enumerate(options)
                        for target, offloaded in enumerate(candidate.offloaded)
                        if offloaded and target <= layer
                    )
                    released = gp.quicksum(
                        x[r, c] * profile.transfer_ms_per_layer
                        for c, candidate in enumerate(options)
                        for target, offloaded in enumerate(candidate.offloaded)
                        if offloaded
                        and max(0, target - candidate.prefetch_distance) <= layer
                    )
                    model.addConstr(cumulative >= due)
                    model.addConstr(cumulative <= released)
            for layer in range(layers):
                communication = gp.quicksum(
                    transfer[r, layer] for r in range(len(profiles))
                )
                model.addConstr(communication <= compute_per_layer + stalls[layer])
                if layer == 0:
                    model.addConstr(stalls[layer] >= communication)
                else:
                    model.addConstr(stalls[layer] >= communication - compute_per_layer)
                model.addConstr(stalls[layer] <= communication)
            token_time = model.addVar(lb=0.0, name="token_time")
            model.addConstr(
                token_time == compute_per_layer * layers + gp.quicksum(stalls.values())
            )
            violation = model.addVars(len(profiles), vtype=GRB.BINARY, name="violation")
            big_m = max(
                sum(p.transfer_ms_per_layer for p in profiles) * layers
                + compute_per_layer * layers,
                1.0,
            )
            for r, profile in enumerate(profiles):
                model.addConstr(
                    token_time - profile.deposit_ms - profile.tbt_slo_ms
                    <= big_m * violation[r]
                )
            model.addConstr(
                gp.quicksum(violation.values()) <= self.config.max_slo_violations
            )
            model.setObjectiveN(token_time, 0, priority=2, weight=1)
            model.setObjectiveN(-window, 1, priority=1, weight=1)
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                self._last_solver_status = "deadline_no_incumbent"
                return None
            model.Params.TimeLimit = remaining
            model.optimize()
        except gp.GurobiError:
            self._last_solver_status = "gurobi_error"
            return None
        if model.SolCount == 0:
            self._last_solver_status = "no_incumbent"
            return None
        chosen = tuple(
            options[max(range(len(options)), key=lambda c: x[r, c].X)]
            for r, options in enumerate(candidates)
        )
        self._last_solver_status = (
            "optimal" if model.Status == GRB.OPTIMAL else "limit_incumbent"
        )
        return (
            chosen,
            self._token_time(profiles, chosen),
            self._placement_window(profiles, chosen),
        )

    def _select_highs(
        self,
        profiles: list[RequestProfile],
        candidates: tuple[tuple[_Candidate, ...], ...],
        *,
        deadline: float | None = None,
    ) -> tuple[tuple[_Candidate, ...], float, int] | None:
        """Solve the paper MILP with SciPy's bundled native HiGHS backend.

        The variables, feasible region, and hierarchical objectives mirror
        ``_select_gurobi``.  HiGHS receives both objectives in one model:
        minimize token time first, then maximize the placement window without
        degrading the primary objective beyond Gurobi's default 1e-6 absolute
        multi-objective tolerance.  Model construction and the complete solve
        share the caller's one end-to-end deadline.
        """
        try:
            import numpy as np
            from scipy.optimize._highspy import _core as highs
            from scipy.sparse import coo_array
        except ImportError:
            self._last_solver_status = "highs_unavailable"
            return None

        if deadline is None:
            deadline = time.perf_counter() + self.config.solver_timeout_ms / 1000
        layers = self.config.num_layers
        request_count = len(profiles)
        max_window = self.config.max_plan_steps

        next_variable = 0

        def variables(count: int) -> list[int]:
            nonlocal next_variable
            result = list(range(next_variable, next_variable + count))
            next_variable += count
            return result

        x: dict[tuple[int, int], int] = {}
        for r, options in enumerate(candidates):
            for c in range(len(options)):
                x[r, c] = variables(1)[0]

        distances: list[int] = []
        if self.config.uniform_prefetch_distance:
            distances = sorted(
                {
                    candidate.prefetch_distance
                    for options in candidates
                    for candidate in options
                    if any(candidate.offloaded)
                }
            )
        selected_distance = {
            distance: variable
            for distance, variable in zip(distances, variables(len(distances)))
        }
        window = variables(1)[0]
        selected_window = {
            key: variable for key, variable in zip(x, variables(len(x)), strict=True)
        }
        stalls = variables(layers)
        transfer = {
            (r, layer): variable
            for r in range(request_count)
            for layer, variable in zip(range(layers), variables(layers), strict=True)
        }
        token_time = variables(1)[0]
        violation = variables(request_count)
        variable_count = next_variable

        lower_bounds = np.zeros(variable_count, dtype=np.float64)
        upper_bounds = np.full(variable_count, np.inf, dtype=np.float64)
        integrality = np.zeros(variable_count, dtype=np.uint8)
        for variable in (*x.values(), *selected_distance.values(), *violation):
            upper_bounds[variable] = 1.0
            integrality[variable] = 1
        lower_bounds[window] = 1.0
        upper_bounds[window] = float(max_window)
        integrality[window] = 1
        for variable in selected_window.values():
            upper_bounds[variable] = float(max_window)

        row_indices: list[int] = []
        column_indices: list[int] = []
        coefficients: list[float] = []
        constraint_lower: list[float] = []
        constraint_upper: list[float] = []

        def add_constraint(
            values: dict[int, float],
            *,
            lower: float = -np.inf,
            upper: float = np.inf,
        ) -> None:
            row = len(constraint_lower)
            for column, value in values.items():
                if value:
                    row_indices.append(row)
                    column_indices.append(column)
                    coefficients.append(float(value))
            constraint_lower.append(float(lower))
            constraint_upper.append(float(upper))

        for r, options in enumerate(candidates):
            add_constraint(
                {x[r, c]: 1.0 for c in range(len(options))},
                lower=1.0,
                upper=1.0,
            )

        if self.config.uniform_prefetch_distance:
            # Preserve the Gurobi formulation's explicit choice of one
            # non-zero distance.  Normal candidate sets always contain one.
            if selected_distance:
                add_constraint(
                    {variable: 1.0 for variable in selected_distance.values()},
                    lower=1.0,
                    upper=1.0,
                )
            for r, options in enumerate(candidates):
                for c, candidate in enumerate(options):
                    if any(candidate.offloaded):
                        add_constraint(
                            {
                                x[r, c]: 1.0,
                                selected_distance[candidate.prefetch_distance]: -1.0,
                            },
                            upper=0.0,
                        )

        capacity_scale = float(max(self.config.gpu_capacity_bytes, 1))
        add_constraint(
            {
                x[r, c]: candidate.gpu_bytes / capacity_scale
                for r, options in enumerate(candidates)
                for c, candidate in enumerate(options)
            },
            upper=self.config.gpu_capacity_bytes / capacity_scale,
        )

        for key, value in selected_window.items():
            add_constraint({value: 1.0, window: -1.0}, upper=0.0)
            add_constraint({value: 1.0, x[key]: -float(max_window)}, upper=0.0)
            add_constraint(
                {
                    value: 1.0,
                    window: -1.0,
                    x[key]: -float(max_window),
                },
                lower=-float(max_window),
            )

        growth_capacity: dict[int, float] = {}
        for r, options in enumerate(candidates):
            for c, candidate in enumerate(options):
                growth_capacity[x[r, c]] = candidate.gpu_bytes / capacity_scale
                growth_capacity[selected_window[r, c]] = (
                    len(candidate.gpu_layers)
                    * profiles[r].kv_growth_bytes_per_step
                    / capacity_scale
                )
        add_constraint(
            growth_capacity,
            upper=self.config.gpu_capacity_bytes / capacity_scale,
        )

        compute_per_layer = max(profile.compute_ms for profile in profiles) / layers
        for r, options in enumerate(candidates):
            profile = profiles[r]
            for layer in range(layers):
                cumulative = {transfer[r, current]: 1.0 for current in range(layer + 1)}
                due = dict(cumulative)
                released = dict(cumulative)
                for c, candidate in enumerate(options):
                    due_count = sum(
                        offloaded and target <= layer
                        for target, offloaded in enumerate(candidate.offloaded)
                    )
                    release_count = sum(
                        offloaded
                        and max(0, target - candidate.prefetch_distance) <= layer
                        for target, offloaded in enumerate(candidate.offloaded)
                    )
                    due[x[r, c]] = -profile.transfer_ms_per_layer * due_count
                    released[x[r, c]] = -profile.transfer_ms_per_layer * release_count
                add_constraint(due, lower=0.0)
                add_constraint(released, upper=0.0)

        for layer in range(layers):
            communication = {transfer[r, layer]: 1.0 for r in range(request_count)}
            communication[stalls[layer]] = -1.0
            add_constraint(
                communication,
                upper=0.0 if layer == 0 else compute_per_layer,
            )
            stall_upper = {
                stalls[layer]: 1.0,
                **{transfer[r, layer]: -1.0 for r in range(request_count)},
            }
            add_constraint(stall_upper, upper=0.0)

        add_constraint(
            {token_time: 1.0, **{stall: -1.0 for stall in stalls}},
            lower=compute_per_layer * layers,
            upper=compute_per_layer * layers,
        )
        big_m = max(
            sum(profile.transfer_ms_per_layer for profile in profiles) * layers
            + compute_per_layer * layers,
            1.0,
        )
        for r, profile in enumerate(profiles):
            add_constraint(
                {token_time: 1.0, violation[r]: -big_m},
                upper=profile.deposit_ms + profile.tbt_slo_ms,
            )
        add_constraint(
            {variable: 1.0 for variable in violation},
            upper=float(self.config.max_slo_violations),
        )

        matrix = coo_array(
            (coefficients, (row_indices, column_indices)),
            shape=(len(constraint_lower), variable_count),
        ).tocsc()
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            self._last_solver_status = "deadline_no_incumbent"
            return None

        def finite_highs_bound(value: float) -> float:
            if np.isneginf(value):
                return -highs.kHighsInf
            if np.isposinf(value):
                return highs.kHighsInf
            return float(value)

        lp = highs.HighsLp()
        lp.num_col_ = variable_count
        lp.num_row_ = len(constraint_lower)
        lp.col_cost_ = np.zeros(variable_count, dtype=np.float64)
        lp.col_lower_ = np.asarray(lower_bounds, dtype=np.float64)
        lp.col_upper_ = np.asarray(
            [finite_highs_bound(value) for value in upper_bounds],
            dtype=np.float64,
        )
        lp.row_lower_ = np.asarray(
            [finite_highs_bound(value) for value in constraint_lower],
            dtype=np.float64,
        )
        lp.row_upper_ = np.asarray(
            [finite_highs_bound(value) for value in constraint_upper],
            dtype=np.float64,
        )
        lp.integrality_ = [
            highs.HighsVarType.kInteger if value else highs.HighsVarType.kContinuous
            for value in integrality
        ]
        lp.a_matrix_.format_ = highs.MatrixFormat.kColwise
        lp.a_matrix_.num_col_ = variable_count
        lp.a_matrix_.num_row_ = len(constraint_lower)
        lp.a_matrix_.start_ = matrix.indptr.astype(np.int32, copy=False)
        lp.a_matrix_.index_ = matrix.indices.astype(np.int32, copy=False)
        lp.a_matrix_.value_ = matrix.data.astype(np.float64, copy=False)

        primary_objective = highs.HighsLinearObjective()
        primary_coefficients = np.zeros(variable_count, dtype=np.float64)
        primary_coefficients[token_time] = 1.0
        primary_objective.coefficients = primary_coefficients
        primary_objective.priority = 2
        primary_objective.weight = 1.0
        primary_objective.abs_tolerance = 1e-6
        primary_objective.rel_tolerance = 0.0

        secondary_objective = highs.HighsLinearObjective()
        secondary_coefficients = np.zeros(variable_count, dtype=np.float64)
        secondary_coefficients[window] = -1.0
        secondary_objective.coefficients = secondary_coefficients
        secondary_objective.priority = 1
        secondary_objective.weight = 1.0
        secondary_objective.abs_tolerance = 0.0
        secondary_objective.rel_tolerance = 0.0

        solver = highs._Highs()
        try:
            if solver.setOptionValue("output_flag", False) == highs.HighsStatus.kError:
                raise RuntimeError("HiGHS rejected option output_flag")
            if solver.passModel(lp) == highs.HighsStatus.kError:
                raise RuntimeError("HiGHS rejected the OrbitFlow model")
            for option, value in (
                ("blend_multi_objectives", False),
                ("presolve", "on"),
                ("mip_rel_gap", 0.0),
                ("mip_feasibility_tolerance", 1e-7),
                ("time_limit", remaining),
            ):
                if solver.setOptionValue(option, value) == highs.HighsStatus.kError:
                    raise RuntimeError(f"HiGHS rejected option {option}")
            if (
                solver.addLinearObjective(primary_objective) == highs.HighsStatus.kError
                or solver.addLinearObjective(secondary_objective)
                == highs.HighsStatus.kError
            ):
                raise RuntimeError("HiGHS rejected hierarchical objectives")
            run_status = solver.run()
            model_status = solver.getModelStatus()
            solution = solver.getSolution()
        except (RuntimeError, ValueError, TypeError):
            self._last_solver_status = "highs_error"
            return None

        if run_status == highs.HighsStatus.kError:
            self._last_solver_status = "highs_error"
            return None
        # HiGHS may leave a previous/presolve column vector marked valid even
        # when the final model status proves there is no feasible incumbent.
        # Classify the authoritative model status before inspecting values.
        if model_status == highs.HighsModelStatus.kInfeasible:
            self._last_solver_status = "highs_status_2"
            return None
        if model_status in {
            highs.HighsModelStatus.kUnbounded,
            highs.HighsModelStatus.kUnboundedOrInfeasible,
        }:
            self._last_solver_status = "highs_status_3"
            return None
        if not solution.value_valid:
            if model_status == highs.HighsModelStatus.kTimeLimit:
                self._last_solver_status = "deadline_no_incumbent"
            elif model_status == highs.HighsModelStatus.kInfeasible:
                self._last_solver_status = "highs_status_2"
            elif model_status in {
                highs.HighsModelStatus.kUnbounded,
                highs.HighsModelStatus.kUnboundedOrInfeasible,
            }:
                self._last_solver_status = "highs_status_3"
            else:
                self._last_solver_status = "highs_status_4"
            return None

        solution_values = solution.col_value

        chosen_list: list[_Candidate] = []
        for r, options in enumerate(candidates):
            values = [float(solution_values[x[r, c]]) for c in range(len(options))]
            if (
                not all(np.isfinite(value) for value in values)
                or abs(sum(values) - 1.0) > 1e-5
                or any(min(abs(value), abs(value - 1.0)) > 1e-5 for value in values)
            ):
                self._last_solver_status = "invalid_incumbent"
                return None
            selected = max(range(len(options)), key=values.__getitem__)
            chosen_list.append(options[selected])
        chosen = tuple(chosen_list)
        token_time_value = self._token_time(profiles, chosen)
        window_value = self._placement_window(profiles, chosen)
        if not np.isfinite(token_time_value):
            self._last_solver_status = "invalid_incumbent"
            return None
        if (
            self.config.uniform_prefetch_distance
            and len(
                {
                    candidate.prefetch_distance
                    for candidate in chosen
                    if any(candidate.offloaded)
                }
            )
            > 1
        ):
            self._last_solver_status = "invalid_incumbent"
            return None
        gpu_bytes = sum(candidate.gpu_bytes for candidate in chosen)
        growth = sum(
            len(candidate.gpu_layers) * profile.kv_growth_bytes_per_step
            for profile, candidate in zip(profiles, chosen, strict=True)
        )
        if gpu_bytes + window_value * growth > self.config.gpu_capacity_bytes:
            self._last_solver_status = "invalid_incumbent"
            return None
        violations = sum(
            max(0.0, token_time_value - profile.deposit_ms) > profile.tbt_slo_ms
            for profile in profiles
        )
        if violations > self.config.max_slo_violations:
            self._last_solver_status = "invalid_incumbent"
            return None

        if model_status == highs.HighsModelStatus.kOptimal:
            self._last_solver_status = "optimal"
        elif model_status == highs.HighsModelStatus.kTimeLimit:
            self._last_solver_status = "limit_incumbent"
        else:
            self._last_solver_status = "highs_status_4"
        return chosen, token_time_value, window_value

    def _select_search(
        self,
        profiles: list[RequestProfile],
        candidates: tuple[tuple[_Candidate, ...], ...],
        *,
        deadline: float | None = None,
    ) -> tuple[tuple[_Candidate, ...], float, int] | None:
        if deadline is None:
            deadline = time.perf_counter() + self.config.solver_timeout_ms / 1000
        best: tuple[tuple[float, int, int], tuple[_Candidate, ...]] | None = None
        if self.config.uniform_prefetch_distance:
            # The MILP constrains every offloaded request to one shared
            # distance while permitting a fully resident request, for which a
            # prefetch distance is immaterial.  Enumerate that same candidate
            # space under the shared end-to-end deadline.
            by_distance = [
                {candidate.prefetch_distance: candidate for candidate in options}
                for options in candidates
            ]
            common_distances = set(by_distance[0]).difference({0})
            for options in by_distance[1:]:
                common_distances.intersection_update(set(options).difference({0}))
            per_distance = (
                itertools.product(
                    *(
                        tuple(
                            candidate
                            for candidate in (options[distance], options.get(0))
                            if candidate is not None
                        )
                        for options in by_distance
                    )
                )
                for distance in sorted(common_distances)
            )
            all_resident = tuple(options[0] for options in by_distance)
            choices = itertools.chain(
                (all_resident,), itertools.chain.from_iterable(per_distance)
            )
        else:
            choices = itertools.product(*candidates)
        timed_out = False
        for chosen in choices:
            if time.perf_counter() >= deadline:
                timed_out = True
                break
            gpu_bytes = sum(candidate.gpu_bytes for candidate in chosen)
            growth = sum(
                len(candidate.gpu_layers) * profile.kv_growth_bytes_per_step
                for profile, candidate in zip(profiles, chosen, strict=True)
            )
            if gpu_bytes + growth > self.config.gpu_capacity_bytes:
                continue
            if (
                self.config.uniform_prefetch_distance
                and len(
                    {
                        candidate.prefetch_distance
                        for candidate in chosen
                        if any(candidate.offloaded)
                    }
                )
                > 1
            ):
                continue
            token_time = self._token_time(profiles, chosen)
            violations = sum(
                max(0.0, token_time - profile.deposit_ms) > profile.tbt_slo_ms
                for profile in profiles
            )
            if violations > self.config.max_slo_violations:
                continue
            window = self._placement_window(profiles, chosen)
            score = (token_time, -window, gpu_bytes)
            if best is None or score < best[0]:
                best = (score, chosen)
        if best is None:
            self._last_solver_status = (
                "deadline_no_incumbent" if timed_out else "infeasible"
            )
            return None
        self._last_solver_status = (
            "deadline_incumbent" if timed_out else "exhaustive_optimal"
        )
        return (
            best[1],
            best[0][0],
            self._placement_window(profiles, best[1]),
        )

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
