# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import time
from collections.abc import Iterable

from vllm.v1.orbitflow.solver import (
    SolverBackend,
    SolverBackendUnavailable,
    SolverCandidate,
    SolverProblem,
    SolverResult,
)


class GurobiSolverBackend(SolverBackend):
    name = "gurobi"

    def solve(self, problem: SolverProblem) -> SolverResult:
        try:
            import gurobipy as gp
            from gurobipy import GRB
        except ImportError as exc:
            raise SolverBackendUnavailable(
                self.name,
                "unavailable",
                "Gurobi is the configured OrbitFlow solver, but gurobipy is not "
                "installed. Install gurobipy or select solver_backend=highs/auto.",
            ) from exc

        config = problem.config
        profiles = problem.profiles
        candidates = problem.candidates
        remaining = problem.deadline - time.perf_counter()
        if remaining <= 0:
            return SolverResult(None, "deadline_no_incumbent")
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
            if config.uniform_prefetch_distance:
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
                <= config.gpu_capacity_bytes
            )
            window = model.addVar(
                lb=1,
                ub=config.max_plan_steps,
                vtype=GRB.INTEGER,
                name="decode_window",
            )
            selected_window = {}
            for r, options in enumerate(candidates):
                for c in range(len(options)):
                    value = model.addVar(
                        lb=0,
                        ub=config.max_plan_steps,
                        name=f"selected_window_{r}_{c}",
                    )
                    selected_window[r, c] = value
                    model.addConstr(value <= window)
                    model.addConstr(value <= config.max_plan_steps * x[r, c])
                    model.addConstr(
                        value >= window - config.max_plan_steps * (1 - x[r, c])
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
                <= config.gpu_capacity_bytes
            )

            layers = config.num_layers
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
                gp.quicksum(violation.values()) <= config.max_slo_violations
            )
            model.setObjectiveN(token_time, 0, priority=2, weight=1)
            model.setObjectiveN(-window, 1, priority=1, weight=1)
            remaining = problem.deadline - time.perf_counter()
            if remaining <= 0:
                return SolverResult(None, "deadline_no_incumbent")
            model.Params.MIPGap = 0.0
            model.Params.TimeLimit = remaining
            model.optimize()
        except gp.GurobiError as exc:
            raise SolverBackendUnavailable(
                self.name,
                "gurobi_error",
                f"Gurobi could not solve the OrbitFlow placement model: {exc}",
            ) from exc
        if model.SolCount == 0:
            if model.Status == GRB.INFEASIBLE:
                return SolverResult(None, "infeasible")
            if model.Status == GRB.TIME_LIMIT:
                return SolverResult(None, "deadline_no_incumbent")
            return SolverResult(None, f"gurobi_status_{model.Status}")
        chosen = tuple(
            options[max(range(len(options)), key=lambda c: x[r, c].X)]
            for r, options in enumerate(candidates)
        )
        status = "optimal" if model.Status == GRB.OPTIMAL else "limit_incumbent"
        return SolverResult(
            (
                chosen,
                problem.token_time(profiles, chosen),
                problem.placement_window(profiles, chosen),
            ),
            status,
        )


class SearchSolverBackend(SolverBackend):
    name = "search"

    def solve(self, problem: SolverProblem) -> SolverResult:
        config = problem.config
        profiles = problem.profiles
        candidates = problem.candidates
        best: tuple[tuple[float, int, int], tuple[SolverCandidate, ...]] | None = None
        choices: Iterable[tuple[SolverCandidate, ...]]
        if config.uniform_prefetch_distance:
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
            if time.perf_counter() >= problem.deadline:
                timed_out = True
                break
            gpu_bytes = sum(candidate.gpu_bytes for candidate in chosen)
            growth = sum(
                len(candidate.gpu_layers) * profile.kv_growth_bytes_per_step
                for profile, candidate in zip(profiles, chosen, strict=True)
            )
            if gpu_bytes + growth > config.gpu_capacity_bytes:
                continue
            if (
                config.uniform_prefetch_distance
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
            token_time = problem.token_time(profiles, chosen)
            violations = sum(
                max(0.0, token_time - profile.deposit_ms) > profile.tbt_slo_ms
                for profile in profiles
            )
            if violations > config.max_slo_violations:
                continue
            window = problem.placement_window(profiles, chosen)
            score = (token_time, -window, gpu_bytes)
            if best is None or score < best[0]:
                best = (score, chosen)
        if best is None:
            return SolverResult(
                None,
                "deadline_no_incumbent" if timed_out else "infeasible",
            )
        return SolverResult(
            (
                best[1],
                best[0][0],
                problem.placement_window(profiles, best[1]),
            ),
            "deadline_incumbent" if timed_out else "exhaustive_optimal",
        )


class HighsSolverBackend(SolverBackend):
    name = "highs"

    def solve(self, problem: SolverProblem) -> SolverResult:
        """Solve the paper MILP with SciPy's bundled native HiGHS backend."""
        try:
            import numpy as np
            from scipy.optimize._highspy import _core as highs
            from scipy.sparse import coo_array
        except ImportError as exc:
            raise SolverBackendUnavailable(
                self.name,
                "highs_unavailable",
                "HiGHS is unavailable; install a SciPy build with native HiGHS "
                "support or select another solver backend.",
            ) from exc

        config = problem.config
        profiles = problem.profiles
        candidates = problem.candidates
        layers = config.num_layers
        request_count = len(profiles)
        max_window = config.max_plan_steps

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
        if config.uniform_prefetch_distance:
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

        if config.uniform_prefetch_distance:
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

        capacity_scale = float(max(config.gpu_capacity_bytes, 1))
        add_constraint(
            {
                x[r, c]: candidate.gpu_bytes / capacity_scale
                for r, options in enumerate(candidates)
                for c, candidate in enumerate(options)
            },
            upper=config.gpu_capacity_bytes / capacity_scale,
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
            upper=config.gpu_capacity_bytes / capacity_scale,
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
            upper=float(config.max_slo_violations),
        )

        matrix = coo_array(
            (coefficients, (row_indices, column_indices)),
            shape=(len(constraint_lower), variable_count),
        ).tocsc()
        remaining = problem.deadline - time.perf_counter()
        if remaining <= 0:
            return SolverResult(None, "deadline_no_incumbent")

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
            for option, option_value in (
                ("blend_multi_objectives", False),
                ("presolve", "on"),
                ("mip_rel_gap", 0.0),
                ("mip_feasibility_tolerance", 1e-7),
                ("time_limit", remaining),
            ):
                if (
                    solver.setOptionValue(option, option_value)
                    == highs.HighsStatus.kError
                ):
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
            return SolverResult(None, "highs_error")

        if run_status == highs.HighsStatus.kError:
            return SolverResult(None, "highs_error")
        if model_status == highs.HighsModelStatus.kInfeasible:
            return SolverResult(None, "highs_status_2")
        if model_status in {
            highs.HighsModelStatus.kUnbounded,
            highs.HighsModelStatus.kUnboundedOrInfeasible,
        }:
            return SolverResult(None, "highs_status_3")
        if not solution.value_valid:
            if model_status == highs.HighsModelStatus.kTimeLimit:
                status = "deadline_no_incumbent"
            elif model_status == highs.HighsModelStatus.kInfeasible:
                status = "highs_status_2"
            elif model_status in {
                highs.HighsModelStatus.kUnbounded,
                highs.HighsModelStatus.kUnboundedOrInfeasible,
            }:
                status = "highs_status_3"
            else:
                status = "highs_status_4"
            return SolverResult(None, status)

        solution_values = solution.col_value
        chosen_list: list[SolverCandidate] = []
        for r, options in enumerate(candidates):
            values = [float(solution_values[x[r, c]]) for c in range(len(options))]
            if (
                not all(np.isfinite(value) for value in values)
                or abs(sum(values) - 1.0) > 1e-5
                or any(min(abs(value), abs(value - 1.0)) > 1e-5 for value in values)
            ):
                return SolverResult(None, "invalid_incumbent")
            selected = max(range(len(options)), key=values.__getitem__)
            chosen_list.append(options[selected])
        chosen = tuple(chosen_list)
        token_time_value = problem.token_time(profiles, chosen)
        window_value = problem.placement_window(profiles, chosen)
        if not np.isfinite(token_time_value):
            return SolverResult(None, "invalid_incumbent")
        if (
            config.uniform_prefetch_distance
            and len(
                {
                    candidate.prefetch_distance
                    for candidate in chosen
                    if any(candidate.offloaded)
                }
            )
            > 1
        ):
            return SolverResult(None, "invalid_incumbent")
        gpu_bytes = sum(candidate.gpu_bytes for candidate in chosen)
        growth = sum(
            len(candidate.gpu_layers) * profile.kv_growth_bytes_per_step
            for profile, candidate in zip(profiles, chosen, strict=True)
        )
        if gpu_bytes + window_value * growth > config.gpu_capacity_bytes:
            return SolverResult(None, "invalid_incumbent")
        violations = sum(
            max(0.0, token_time_value - profile.deposit_ms) > profile.tbt_slo_ms
            for profile in profiles
        )
        if violations > config.max_slo_violations:
            return SolverResult(None, "invalid_incumbent")

        if model_status == highs.HighsModelStatus.kOptimal:
            status = "optimal"
        elif model_status == highs.HighsModelStatus.kTimeLimit:
            status = "limit_incumbent"
        else:
            status = "highs_status_4"
        return SolverResult((chosen, token_time_value, window_value), status)
