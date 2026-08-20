# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import random
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.orbitflow_connector import (
    OrbitFlowConnector,
)
from vllm.v1.core.sched.scheduler import Scheduler as CoreScheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheCoordinatorSpec,
    KVCacheGroupSpec,
    KVCacheTensor,
)
from vllm.v1.orbitflow import (
    BatchPlacement,
    OrbitFlowBlockAllocator,
    OrbitFlowConfig,
    OrbitFlowController,
    OrbitFlowPlanner,
    PlacementReason,
    RequestPlacement,
    RequestProfile,
)
from vllm.v1.orbitflow.metadata import OrbitFlowWorkerMetadata
from vllm.v1.orbitflow.scheduler import OrbitFlowConnectorScheduler
from vllm.v1.orbitflow.solver import (
    SolverBackendUnavailable,
    SolverProblem,
    SolverResult,
    get_solver_backend,
    get_solver_backend_order,
)
from vllm.v1.request import RequestStatus


def profile(
    request_id: str,
    *,
    kv_bytes: int = 100,
    transfer_ms: float = 2.0,
    slo_ms: float = 5.0,
) -> RequestProfile:
    return RequestProfile(
        request_id=request_id,
        kv_bytes_per_layer=kv_bytes,
        compute_ms=1.0,
        transfer_ms_per_layer=transfer_ms,
        tbt_slo_ms=slo_ms,
    )


def solve_with_backend(
    planner: OrbitFlowPlanner,
    backend: str,
    profiles: list[RequestProfile],
    *,
    deadline: float | None = None,
) -> SolverResult:
    if deadline is None:
        deadline = time.perf_counter() + planner.config.solver_timeout_ms / 1000
    return get_solver_backend(backend).solve(
        SolverProblem(
            config=planner.config,
            profiles=profiles,
            candidates=tuple(planner._candidates(item) for item in profiles),
            deadline=deadline,
            token_time=planner._token_time,
            placement_window=planner._placement_window,
        )
    )


def test_connector_owns_kv_layout_and_coordinator_policy() -> None:
    layer_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float16,
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=SimpleNamespace(
            kv_connector="OrbitFlowConnector",
            kv_connector_extra_config={
                "prefetch_distance": 1,
                "num_resident_layers": 1,
                "num_staging_blocks": 8,
            },
        ),
    )

    groups = OrbitFlowConnector.customize_kv_cache_groups(
        vllm_config, {"layer.0": layer_spec, "layer.1": layer_spec}
    )

    assert groups is not None
    assert [group.layer_names for group in groups] == [["layer.0"], ["layer.1"]]
    assert OrbitFlowConnector.use_packed_kv_cache(vllm_config, groups)
    coordinator_spec = OrbitFlowConnector.get_kv_cache_coordinator_spec(
        vllm_config, groups, num_blocks=32
    )
    assert coordinator_spec is not None
    assert coordinator_spec.factory.endswith("create_kv_cache_coordinator")
    assert coordinator_spec.config == {
        "num_staging_blocks": 8,
        "num_resident_layers": 1,
    }


def test_connector_rejects_removed_staging_bank_setting() -> None:
    layer_spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float16,
    )
    vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="OrbitFlowConnector",
            kv_connector_extra_config={"num_staging_banks": 2},
        )
    )
    groups = [KVCacheGroupSpec(["layer.0"], layer_spec)]

    with pytest.raises(ValueError, match="one shared staging pool"):
        OrbitFlowConnector.get_kv_cache_coordinator_spec(
            vllm_config, groups, num_blocks=32
        )


def test_solver_backend_defaults_and_auto_order() -> None:
    config = OrbitFlowConfig(num_layers=4, gpu_capacity_bytes=400)

    assert config.solver_backend == "gurobi"
    assert [backend.name for backend in get_solver_backend_order("gurobi")] == [
        "gurobi"
    ]
    assert [backend.name for backend in get_solver_backend_order("auto")] == [
        "gurobi",
        "highs",
        "search",
    ]


def test_explicit_gurobi_reports_unavailable_backend(monkeypatch) -> None:
    backend = get_solver_backend("gurobi")

    def unavailable(*_args) -> SolverResult:
        raise SolverBackendUnavailable("gurobi", "unavailable", "missing Gurobi")

    monkeypatch.setattr(backend, "solve", unavailable)
    planner = OrbitFlowPlanner(OrbitFlowConfig(num_layers=4, gpu_capacity_bytes=400))

    with pytest.raises(RuntimeError, match="missing Gurobi"):
        planner.plan(
            [profile("request")],
            epoch=1,
            step=0,
            reason=PlacementReason.INITIAL,
        )


def test_auto_falls_back_through_registered_backends(monkeypatch) -> None:
    gurobi = get_solver_backend("gurobi")
    highs = get_solver_backend("highs")

    def unavailable(*_args) -> SolverResult:
        raise SolverBackendUnavailable("gurobi", "unavailable", "missing Gurobi")

    monkeypatch.setattr(gurobi, "solve", unavailable)
    monkeypatch.setattr(highs, "solve", lambda *_: SolverResult(None, "highs_error"))
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=400,
            solver_backend="auto",
        )
    )

    placement = planner.plan(
        [profile("request")],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    assert placement.solver_backend == "search"
    assert placement.solver_attempts[:2] == (
        ("gurobi", "unavailable"),
        ("highs", "highs_error"),
    )


def test_gurobi_reports_proven_infeasibility() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=100,
            solver_backend="gurobi",
            solver_timeout_ms=1_000,
        )
    )

    result = solve_with_backend(
        planner,
        "gurobi",
        [profile("request", kv_bytes=100)],
    )

    assert result.selection is None
    assert result.status == "infeasible"


def test_scheduler_accepts_distinct_layer_page_sizes() -> None:
    small = FullAttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.float16,
    )
    large = FullAttentionSpec(
        block_size=16,
        num_kv_heads=4,
        head_size=64,
        dtype=torch.float16,
    )
    stride = small.page_size_bytes + large.page_size_bytes
    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[
            KVCacheTensor(
                size=stride * 32,
                shared_by=["small"],
                block_stride=stride,
            ),
            KVCacheTensor(
                size=stride * 32,
                shared_by=["large"],
                offset=small.page_size_bytes,
                block_stride=stride,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(["small"], small),
            KVCacheGroupSpec(["large"], large),
        ],
        coordinator_spec=KVCacheCoordinatorSpec(
            factory="vllm.v1.orbitflow.coordinator.create_kv_cache_coordinator",
            config={
                "num_staging_blocks": 2,
                "num_resident_layers": 1,
            },
        ),
    )
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        kv_transfer_config=SimpleNamespace(
            kv_connector="OrbitFlowConnector",
            kv_connector_extra_config={
                "async_planning": False,
                "prefetch_distance": 1,
            },
        ),
    )

    scheduler = OrbitFlowConnectorScheduler(vllm_config, kv_cache_config)
    try:
        assert scheduler._layer_page_size_bytes == (
            small.page_size_bytes,
            large.page_size_bytes,
        )
        assert scheduler._page_size_bytes == stride
        assert scheduler._request_layer_bytes(((1, 2), (3,)), (0, 1)) == (
            small.page_size_bytes * 2 + large.page_size_bytes
        )
    finally:
        scheduler.close()


def test_connector_preserves_async_scheduling() -> None:
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=True),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="OrbitFlowConnector",
            kv_connector_extra_config={},
        ),
        speculative_config=None,
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )

    OrbitFlowConnector._validate_config(config)

    assert config.scheduler_config.async_scheduling is True


@pytest.mark.parametrize("method", ["ngram", "ngram_gpu"])
def test_connector_accepts_v1_target_kv_speculative_methods(method: str) -> None:
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=method == "ngram_gpu"),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="OrbitFlowConnector",
            kv_connector_extra_config={},
        ),
        speculative_config=SimpleNamespace(method=method),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )

    OrbitFlowConnector._validate_config(config)


@pytest.mark.parametrize("method", ["eagle", "mtp", "draft_model", "custom_class"])
def test_connector_rejects_speculative_methods_with_unverified_kv_topology(
    method: str,
) -> None:
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(async_scheduling=False),
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_connector="OrbitFlowConnector",
            kv_connector_extra_config={},
        ),
        speculative_config=SimpleNamespace(method=method),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )

    with pytest.raises(
        NotImplementedError,
        match="target-KV-only ngram proposers",
    ):
        OrbitFlowConnector._validate_config(config)


def test_speculative_dirty_range_preserves_optimistic_v1_writes() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._block_size = 16

    # The V1 step starts in a partially filled block and verifies four draft
    # positions, so OrbitFlow must preserve both touched blocks before the
    # accept/reject result is known.
    assert scheduler._provisional_dirty_block_range(
        num_computed_tokens=31,
        num_scheduled_tokens=4,
        num_output_placeholders=0,
    ) == (1, 3)

    # After V1 rejects three positions it corrects the logical frontier. The
    # next step naturally starts from that corrected position; OrbitFlow does
    # not need its own rollback state.
    assert scheduler._provisional_dirty_block_range(
        num_computed_tokens=32,
        num_scheduled_tokens=1,
        num_output_placeholders=0,
    ) == (2, 3)


def test_async_speculative_dirty_range_includes_v1_reconciliation_window() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._block_size = 16

    # The scheduler has optimistically advanced to token 35 while four output
    # positions are still unresolved. A rejection can therefore move the
    # worker's next write back to token 31, across a block boundary.
    assert scheduler._provisional_dirty_block_range(
        num_computed_tokens=35,
        num_scheduled_tokens=4,
        num_output_placeholders=4,
    ) == (1, 3)


def test_planner_uses_request_wise_placements() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(num_layers=4, gpu_capacity_bytes=500, solver_backend="search")
    )

    placement = planner.plan(
        [
            profile("expensive", transfer_ms=3.0),
            profile("cheap", transfer_ms=0.5),
        ],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    assert placement.gpu_bytes <= 500
    assert placement.for_request("expensive").num_gpu_layers == 3
    assert placement.for_request("cheap").num_gpu_layers == 2
    assert all(
        request.prefetch_distance >= 1
        for request in placement.requests
        if request.num_gpu_layers < 4
    )
    assert not placement.paused_request_ids


def test_kv_growth_limits_placement_validity_window() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=500,
            solver_backend="search",
            max_plan_steps=64,
        )
    )
    growing = RequestProfile(
        request_id="request",
        kv_bytes_per_layer=100,
        compute_ms=1,
        transfer_ms_per_layer=2,
        tbt_slo_ms=5,
        kv_growth_bytes_per_step=10,
    )

    placement = planner.plan(
        [growing],
        epoch=1,
        step=7,
        reason=PlacementReason.INITIAL,
    )

    # Four resident layers consume 400 bytes. The remaining 100 bytes cover
    # floor(100 / (4 * 10)) == 2 decode steps before replanning is required.
    assert placement.gpu_bytes == 400
    assert placement.expires_at_step == 9


def test_search_rejects_a_one_step_growth_capacity_violation() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=2,
            gpu_capacity_bytes=150,
            solver_backend="search",
        )
    )
    growing = RequestProfile(
        request_id="request",
        kv_bytes_per_layer=100,
        compute_ms=1,
        transfer_ms_per_layer=0.1,
        tbt_slo_ms=10,
        kv_growth_bytes_per_step=60,
    )

    assert solve_with_backend(planner, "search", [growing]).selection is None


def test_planner_pauses_largest_request_when_infeasible() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(num_layers=4, gpu_capacity_bytes=300, solver_backend="search")
    )

    placement = planner.plan(
        [profile("large", kv_bytes=200), profile("small", kv_bytes=100)],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    assert placement.paused_request_ids == ("large",)
    assert tuple(item.request_id for item in placement.requests) == ("small",)


def test_request_wise_ablation_can_disable_pause_resume() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=600,
            solver_backend="search",
            enable_pause_resume=False,
            max_slo_violations=0,
        )
    )

    placement = planner.plan(
        [
            profile("large", kv_bytes=200, slo_ms=0.1),
            profile("small", kv_bytes=100, slo_ms=0.1),
        ],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    assert not placement.paused_request_ids
    assert {request.request_id for request in placement.requests} == {
        "large",
        "small",
    }


def test_planner_never_pauses_protected_admitted_request() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(num_layers=4, gpu_capacity_bytes=300, solver_backend="search")
    )

    placement = planner.plan(
        [profile("admitted", kv_bytes=150), profile("waiting", kv_bytes=100)],
        epoch=1,
        step=0,
        reason=PlacementReason.BATCH_CHANGED,
        protected_request_ids=frozenset({"admitted"}),
    )

    assert placement.paused_request_ids == ("waiting",)
    assert tuple(item.request_id for item in placement.requests) == ("admitted",)


def test_controller_replans_when_request_becomes_protected() -> None:
    controller = OrbitFlowController(
        OrbitFlowConfig(num_layers=4, gpu_capacity_bytes=300, solver_backend="search")
    )
    initial = controller.update(
        [profile("a", kv_bytes=150), profile("b", kv_bytes=100)], step=0
    )

    protected = controller.update(
        [profile("a", kv_bytes=150), profile("b", kv_bytes=100)],
        step=1,
        protected_request_ids=frozenset({"a"}),
    )

    assert protected is not initial
    assert protected.reason is PlacementReason.BATCH_CHANGED
    assert tuple(item.request_id for item in protected.requests) == ("a",)


def test_token_deposit_can_make_placement_feasible() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(num_layers=4, gpu_capacity_bytes=200, solver_backend="search")
    )
    deposited = RequestProfile(
        request_id="request",
        kv_bytes_per_layer=100,
        compute_ms=1,
        transfer_ms_per_layer=2,
        tbt_slo_ms=5,
        deposit_ms=5,
    )

    placement = planner.plan(
        [deposited],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    assert placement.for_request("request").gpu_layers == (0, 2)
    assert not placement.for_request("request").violates_slo


def test_scheduler_uses_real_token_deposit_count() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._token_deposit_counts = {}
    params = {"orbitflow_deposit_ms": 999.0}

    assert scheduler._deposit_ms("r", 50.0, params) == 999.0

    scheduler.update_token_deposits({"r": 3})

    assert scheduler._deposit_ms("r", 50.0, params) == 150.0


def test_scheduler_applies_token_deposit_slo_ratio() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._token_deposit_enabled = True
    scheduler._token_deposit_slo_ratio = 2.5

    assert scheduler._effective_tbt_slo_ms(40.0) == 100.0


def test_planner_never_pauses_last_request_for_slo_only() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(num_layers=4, gpu_capacity_bytes=200, solver_backend="search")
    )

    placement = planner.plan(
        [profile("request", transfer_ms=100, slo_ms=1)],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    assert not placement.paused_request_ids
    assert placement.for_request("request").violates_slo


def test_planner_fails_fast_when_last_request_exceeds_capacity() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(num_layers=4, gpu_capacity_bytes=100, solver_backend="search")
    )

    with pytest.raises(MemoryError, match="cannot fit"):
        planner.plan(
            [profile("request", kv_bytes=100)],
            epoch=1,
            step=0,
            reason=PlacementReason.INITIAL,
        )


def test_controller_replans_on_batch_change_and_profile_mismatch() -> None:
    controller = OrbitFlowController(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=800,
            solver_backend="search",
            profile_mismatch_ratio=0.1,
        )
    )
    initial = controller.update([profile("a")], step=0)
    same = controller.update([profile("a")], step=0, actual_tbt_ms=100)
    changed = controller.update([profile("a"), profile("b")], step=1)
    mismatched = controller.update(
        [profile("a"), profile("b")],
        step=2,
        actual_tbt_ms=100,
    )

    assert same is initial
    assert changed.epoch == 2
    assert changed.reason is PlacementReason.BATCH_CHANGED
    assert mismatched.epoch == 3
    assert mismatched.reason is PlacementReason.PROFILE_MISMATCH


def test_batch_change_bypasses_replan_stability_interval() -> None:
    controller = OrbitFlowController(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=800,
            solver_backend="search",
            min_replan_interval_steps=16,
        )
    )

    initial = controller.update([profile("a")], step=1)
    changed = controller.update([profile("a"), profile("b")], step=2)

    assert changed is not initial
    assert changed.epoch == 2
    assert changed.reason is PlacementReason.BATCH_CHANGED


def test_async_controller_plans_batch_change_one_step_ahead() -> None:
    controller = OrbitFlowController(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=800,
            solver_backend="search",
            async_planning=True,
        )
    )
    try:
        initial = controller.update([profile("a")], step=0)
        current = controller.update([profile("a"), profile("b")], step=1)

        assert current.epoch == initial.epoch
        assert current.paused_request_ids == ("b",)

        planned = controller.update([profile("a"), profile("b")], step=2)

        assert planned.epoch == initial.epoch + 1
        assert planned.created_at_step == 2
        assert planned.reason is PlacementReason.BATCH_CHANGED
        assert {request.request_id for request in planned.requests} == {"a", "b"}
    finally:
        controller.close()


def test_async_controller_accounts_for_next_token_growth() -> None:
    current = RequestProfile(
        request_id="a",
        kv_bytes_per_layer=100,
        compute_ms=4,
        transfer_ms_per_layer=2,
        tbt_slo_ms=10,
        kv_growth_bytes_per_step=25,
    )

    shifted = OrbitFlowController._profiles_for_next_step([current])

    assert shifted[0].kv_bytes_per_layer == 125
    assert shifted[0].transfer_ms_per_layer == 2.5


def test_async_controller_writes_planner_trace(tmp_path) -> None:
    trace_path = tmp_path / "planner.json"
    controller = OrbitFlowController(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=800,
            solver_backend="search",
            async_planning=True,
            planner_trace_path=str(trace_path),
        )
    )
    controller.update([profile("a")], step=0)
    controller.update([profile("a"), profile("b")], step=1)
    controller.update([profile("a"), profile("b")], step=2)
    controller.close()

    trace = json.loads(trace_path.read_text())
    assert trace["schema_version"] == 1
    assert trace["async_planning"] is True
    assert trace["configured_solver_backend"] == "search"
    assert trace["solver_runtime_versions"]["scipy"]
    assert trace["solver_runtime_versions"]["highs"]
    assert {event["event"] for event in trace["events"]} >= {
        "solve",
        "submit",
        "consume",
    }
    solves = [event for event in trace["events"] if event["event"] == "solve"]
    assert all(event["solver_backend"] for event in solves)
    assert all(event["solver_status"] for event in solves)
    assert all(event["solver_attempts"] for event in solves)


def test_empty_batch_records_explicit_no_op_solver_provenance() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=800,
            solver_backend="highs",
        )
    )

    placement = planner.plan([], epoch=1, step=7, reason=PlacementReason.BATCH_CHANGED)

    assert placement.requests == ()
    assert placement.solver_backend == "no_op"
    assert placement.solver_status == "empty_batch"
    assert placement.solver_attempts == (("no_op", "empty_batch"),)


def test_planner_trace_checkpoint_remains_cumulative(tmp_path) -> None:
    trace_path = tmp_path / "checkpoint.json"
    controller = OrbitFlowController(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=800,
            solver_backend="search",
            async_planning=False,
            planner_trace_path=str(trace_path),
        )
    )
    controller.update([profile("first")], step=0)
    controller.checkpoint_trace()
    first = json.loads(trace_path.read_text())

    controller.update([profile("second")], step=1)
    controller.checkpoint_trace()
    second = json.loads(trace_path.read_text())
    controller.close()

    assert len(second["events"]) > len(first["events"])
    assert json.loads(trace_path.read_text()) == second


def test_scheduler_checkpoints_trace_when_last_request_finishes() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    placement = BatchPlacement(
        epoch=1,
        created_at_step=0,
        expires_at_step=1,
        reason=PlacementReason.INITIAL,
        requests=(),
    )
    scheduler._controller = Mock(update=Mock(return_value=placement))
    scheduler._request_block_ids = {"done": [[]]}
    scheduler._locked_gpu_layers = {"done": ()}
    scheduler._pending_migrations = {}
    scheduler._ready_migrations = {}
    scheduler._applying_migrations = {}
    scheduler._migration_cooldown = set()
    scheduler._prepared_placement = placement
    scheduler._physical_placement = Mock(side_effect=lambda value: value)
    scheduler._migration_deposit_layers = Mock(return_value={})
    scheduler._requests = {}
    scheduler._block_size = 16
    scheduler._step = 0
    output = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[], new_block_ids=[], resumed_req_ids=set()
        ),
        finished_req_ids={"done"},
        preempted_req_ids=None,
        num_scheduled_tokens={},
    )

    scheduler.build_connector_meta(output)

    scheduler._controller.checkpoint_trace.assert_called_once_with()


def test_trace_checkpoint_waits_for_outstanding_plan(monkeypatch, tmp_path) -> None:
    trace_path = tmp_path / "checkpoint-pending.json"
    controller = OrbitFlowController(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=800,
            solver_backend="search",
            async_planning=True,
            planner_trace_path=str(trace_path),
        )
    )
    controller.update([profile("a")], step=0)
    original_plan = controller.planner.plan
    started = threading.Event()
    release = threading.Event()

    def delayed_plan(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return original_plan(*args, **kwargs)

    monkeypatch.setattr(controller.planner, "plan", delayed_plan)
    controller.update([profile("a"), profile("b")], step=1)
    assert started.wait(timeout=5)

    checkpoint = threading.Thread(target=controller.checkpoint_trace)
    checkpoint.start()
    assert checkpoint.is_alive()
    release.set()
    checkpoint.join(timeout=5)

    assert not checkpoint.is_alive()
    trace = json.loads(trace_path.read_text())
    assert any(event["event"] == "solve" for event in trace["events"])
    controller.close()


def test_async_controller_never_applies_stale_batch_plan(monkeypatch) -> None:
    controller = OrbitFlowController(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=800,
            solver_backend="search",
            async_planning=True,
        )
    )
    controller.update([profile("a")], step=0)
    original_plan = controller.planner.plan
    started = threading.Event()
    release = threading.Event()

    def delayed_plan(*args, **kwargs):
        profiles = args[0]
        if {item.request_id for item in profiles} == {"a", "b"}:
            started.set()
            assert release.wait(timeout=5)
        return original_plan(*args, **kwargs)

    monkeypatch.setattr(controller.planner, "plan", delayed_plan)
    try:
        controller.update([profile("a"), profile("b")], step=1)
        assert started.wait(timeout=5)

        stale = controller.update([profile("a"), profile("c")], step=2)
        assert stale.paused_request_ids == ("c",)

        release.set()
        controller._pending.future.result(timeout=5)
        waiting = controller.update([profile("a"), profile("c")], step=3)
        assert waiting.paused_request_ids == ("c",)

        current = controller.update([profile("a"), profile("c")], step=4)
        assert {request.request_id for request in current.requests} == {"a", "c"}
        assert "b" not in {request.request_id for request in current.requests}
    finally:
        release.set()
        controller.close()


def test_async_controller_propagates_solver_failure(monkeypatch) -> None:
    controller = OrbitFlowController(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=800,
            solver_backend="search",
            async_planning=True,
        )
    )
    controller.update([profile("a")], step=0)

    def fail(*args, **kwargs):
        raise RuntimeError("solver failed")

    monkeypatch.setattr(controller.planner, "plan", fail)
    try:
        controller.update([profile("a"), profile("b")], step=1)
        with pytest.raises(RuntimeError, match="solver failed"):
            controller.update([profile("a"), profile("b")], step=2)
    finally:
        controller.close()


def test_gurobi_timeout_without_incumbent_uses_capacity_fallback(monkeypatch) -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=400,
            solver_backend="gurobi",
            solver_timeout_ms=1,
        )
    )
    monkeypatch.setattr(
        get_solver_backend("gurobi"),
        "solve",
        lambda *_: SolverResult(None, "deadline_no_incumbent"),
    )

    placement = planner.plan(
        [profile("request", slo_ms=0.1)],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    assert tuple(request.request_id for request in placement.requests) == ("request",)
    assert placement.for_request("request").violates_slo


def test_no_pause_planning_uses_one_end_to_end_timeout_budget() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=8,
            gpu_capacity_bytes=2_400,
            solver_backend="search",
            solver_timeout_ms=20,
            enable_pause_resume=False,
            max_slo_violations=0,
        )
    )
    profiles = [profile(f"request-{index}", slo_ms=0.01) for index in range(8)]

    started = time.perf_counter()
    placement = planner.plan(
        profiles,
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 0.1
    assert not placement.paused_request_ids
    assert placement.admission_deferred_request_ids


def test_uniform_search_respects_the_shared_deadline() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=32,
            gpu_capacity_bytes=10**12,
            solver_backend="search",
            solver_timeout_ms=100,
            uniform_prefetch_distance=True,
            max_prefetch_distance=7,
            max_slo_violations=32,
        )
    )
    profiles = [profile(f"request-{index}") for index in range(24)]

    started = time.perf_counter()
    placement = planner.plan(
        profiles,
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 0.15
    offload_distances = {
        request.prefetch_distance
        for request in placement.requests
        if request.prefetch_distance > 0
    }
    assert len(offload_distances) <= 1


def test_shutdown_waits_for_outstanding_plan_and_flushes_trace(
    monkeypatch, tmp_path
) -> None:
    trace_path = tmp_path / "shutdown.json"
    controller = OrbitFlowController(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=800,
            solver_backend="search",
            async_planning=True,
            planner_trace_path=str(trace_path),
        )
    )
    controller.update([profile("a")], step=0)
    original_plan = controller.planner.plan
    started = threading.Event()
    release = threading.Event()

    def delayed_plan(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return original_plan(*args, **kwargs)

    monkeypatch.setattr(controller.planner, "plan", delayed_plan)
    controller.update([profile("a"), profile("b")], step=1)
    assert started.wait(timeout=5)

    shutdown = threading.Thread(target=controller.close)
    shutdown.start()
    assert shutdown.is_alive()
    release.set()
    shutdown.join(timeout=5)

    assert not shutdown.is_alive()
    assert controller._executor is None
    trace = json.loads(trace_path.read_text())
    assert any(event["event"] == "solve" for event in trace["events"])


def test_promotion_only_migration_updates_same_step_placement() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    target = RequestPlacement("request", (0, 1), 1.0, 200, False)
    scheduler._controller = Mock(
        update=Mock(
            return_value=BatchPlacement(
                epoch=2,
                created_at_step=1,
                expires_at_step=2,
                reason=PlacementReason.BATCH_CHANGED,
                requests=(target,),
            )
        )
    )
    scheduler._num_layers = 2
    scheduler._block_size = 16
    scheduler._page_size_bytes = 100
    scheduler._transfer_bandwidth = 12.0
    scheduler._compute_ms = 0.1
    scheduler._default_tbt_slo_ms = 100.0
    scheduler._measured_bandwidth_bytes_per_ms = None
    scheduler._measured_layer_ms = None
    scheduler._last_actual_tbt_ms = None
    scheduler._requests = {}
    scheduler._locked_gpu_layers = {"request": (0,)}
    scheduler._pending_migrations = {}
    scheduler._ready_migrations = {}
    scheduler._applying_migrations = {}
    scheduler._migration_cooldown = set()
    scheduler._request_block_ids = {"request": [[1], [2]]}
    scheduler._prepared_placement = None
    scheduler._physical_placement = Mock(side_effect=lambda placement: placement)
    scheduler._enforce_physical_capacity = Mock(side_effect=lambda placement: placement)
    request = SimpleNamespace(
        request_id="request",
        num_tokens=16,
        kv_transfer_params=None,
    )

    placement = scheduler.prepare_requests([request], step=1)

    assert placement.for_request("request").gpu_layers == (0,)
    migrations = scheduler.take_ready_migrations()
    assert migrations == {"request": ((0,), (0, 1))}
    scheduler.update_migrated_block_ids({"request": ([10], [20])})
    assert scheduler._prepared_placement.for_request("request").gpu_layers == (0, 1)
    assert scheduler._migration_cooldown == {"request"}


def test_promotions_wait_for_all_pending_demotions() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._locked_gpu_layers = {
        "promote": (0,),
        "demote": (0, 1),
    }
    scheduler._pending_migrations = {
        "promote": (0, 1),
        "demote": (0,),
    }
    scheduler._ready_migrations = {}

    scheduler._release_ready_promotions()
    assert scheduler.take_ready_migrations() == {}

    scheduler._mark_migration_ready("demote")
    scheduler._release_ready_promotions()

    assert scheduler.take_ready_migrations() == {
        "demote": ((0, 1), (0,)),
        "promote": ((0,), (0, 1)),
    }


def test_promotions_wait_for_resident_pool_capacity() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._locked_gpu_layers = {"first": (0,), "second": (0,)}
    scheduler._pending_migrations = {
        "first": (0, 1),
        "second": (0, 1),
    }
    scheduler._ready_migrations = {}
    scheduler._held_request_ids = set()
    scheduler._resident_capacity_blocks = 9
    scheduler._request_block_ids = {
        "first": [[1, 2, 3], [4, 5, 6]],
        "second": [[7, 8, 9], [10, 11, 12]],
    }

    scheduler._release_ready_promotions()

    assert scheduler.take_ready_migrations() == {
        "first": ((0,), (0, 1)),
    }
    assert scheduler._pending_migrations == {"second": (0, 1)}


def test_held_request_promotion_remains_pending() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._locked_gpu_layers = {"held": (0,)}
    scheduler._pending_migrations = {"held": (0, 1)}
    scheduler._ready_migrations = {}
    scheduler._held_request_ids = {"held"}
    scheduler._resident_capacity_blocks = 10
    scheduler._request_block_ids = {"held": [[1], [2]]}

    scheduler._release_ready_promotions()

    assert scheduler.take_ready_migrations() == {}
    assert scheduler._pending_migrations == {"held": (0, 1)}


def test_ready_promotions_are_rechecked_against_actual_free_blocks() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._request_block_ids = {
        "first": [[1, 2], [3, 4, 5]],
        "second": [[6, 7], [8, 9, 10]],
    }
    scheduler._ready_migrations = {
        "first": ((0,), (0, 1)),
        "second": ((0,), (0, 1)),
    }
    scheduler._applying_migrations = {}

    assert scheduler.take_ready_migrations(available_blocks=4) == {
        "first": ((0,), (0, 1)),
    }
    assert scheduler._ready_migrations == {
        "second": ((0,), (0, 1)),
    }


def test_ready_demotions_release_capacity_before_promotions() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._request_block_ids = {
        "demote": [[1, 2], [3, 4, 5]],
        "promote": [[6, 7], [8, 9, 10]],
    }
    scheduler._ready_migrations = {
        "promote": ((0,), (0, 1)),
        "demote": ((0, 1), (0,)),
    }
    scheduler._applying_migrations = {}

    assert scheduler.take_ready_migrations(available_blocks=0) == {
        "demote": ((0, 1), (0,)),
        "promote": ((0,), (0, 1)),
    }
    assert scheduler._ready_migrations == {}


def test_ready_migration_waits_for_request_inflight_fence() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    migration = ((0, 1), (0,))
    scheduler._ready_migrations = {"request": migration}
    scheduler._applying_migrations = {}

    assert (
        scheduler.take_ready_migrations(in_flight_request_ids=frozenset({"request"}))
        == {}
    )
    assert scheduler.take_fenced_migration_request_ids() == ("request",)
    assert scheduler.take_fenced_migration_request_ids() == ()
    assert scheduler._ready_migrations == {"request": migration}

    assert scheduler.take_ready_migrations() == {"request": migration}
    assert scheduler._ready_migrations == {}


def test_inflight_fence_does_not_block_other_ready_migrations() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._request_block_ids = {
        "in-flight": [[1], [2]],
        "idle": [[3], [4]],
    }
    scheduler._ready_migrations = {
        "in-flight": ((0, 1), (0,)),
        "idle": ((0, 1), (0,)),
    }
    scheduler._applying_migrations = {}

    assert scheduler.take_ready_migrations(
        available_blocks=0,
        in_flight_request_ids=frozenset({"in-flight"}),
    ) == {"idle": ((0, 1), (0,))}
    assert scheduler.take_fenced_migration_request_ids() == ("in-flight",)
    assert scheduler._ready_migrations == {
        "in-flight": ((0, 1), (0,)),
    }


def test_core_tracks_request_gpu_fences() -> None:
    scheduler = CoreScheduler.__new__(CoreScheduler)
    scheduler.processed_step_seq = 4
    scheduler.requests = {
        "done": SimpleNamespace(request_id="done", last_sched_seq=4),
        "in-flight": SimpleNamespace(request_id="in-flight", last_sched_seq=5),
    }

    assert scheduler._get_in_flight_request_ids() == frozenset({"in-flight"})


def test_layer_swap_is_split_into_demotion_then_promotion() -> None:
    assert OrbitFlowConnectorScheduler._migration_phase((0, 1, 3), (0, 2, 3)) == (0, 3)
    assert OrbitFlowConnectorScheduler._migration_phase((0, 3), (0, 2, 3)) == (0, 2, 3)


def test_migration_requires_enough_remaining_decode_tokens() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._min_migration_remaining_tokens = 32

    assert scheduler._migration_has_decode_budget(
        SimpleNamespace(num_output_tokens=0, max_tokens=24)
    )
    assert not scheduler._migration_has_decode_budget(
        SimpleNamespace(num_output_tokens=1, max_tokens=24)
    )
    assert scheduler._migration_has_decode_budget(
        SimpleNamespace(num_output_tokens=96, max_tokens=128)
    )


def test_migration_restore_blocks_are_not_zeroed() -> None:
    scheduler = CoreScheduler.__new__(CoreScheduler)
    scheduler.kv_cache_manager = Mock(take_new_block_ids=Mock(return_value=[1, 2, 3]))
    scheduler.needs_kv_cache_zeroing = True
    scheduler._skip_zero_block_ids = {2}

    assert scheduler._get_new_block_ids_to_zero() == [1, 3]
    assert not scheduler._skip_zero_block_ids


def test_deposit_metadata_only_includes_scheduled_requests() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._locked_gpu_layers = {
        "active": (0, 1),
        "inactive": (0, 1),
    }
    scheduler._pending_migrations = {
        "active": (0,),
        "inactive": (0,),
    }

    assert scheduler._migration_deposit_layers({"active"}) == {"active": (1,)}


def test_migration_refreshes_connector_block_ids() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._request_block_ids = {"request": [[1, 2], [3, 4]]}

    scheduler.update_migrated_block_ids({"request": ([10, 11], [20, 21])})

    assert scheduler._request_block_ids == {"request": [[10, 11], [20, 21]]}


def test_request_arriving_during_step_gets_initial_residence() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._requests = {}
    scheduler._locked_gpu_layers = {}
    scheduler._initial_gpu_layers = (0, 1)
    scheduler._default_prefetch_distance = 1
    scheduler._prepared_placement = BatchPlacement(
        epoch=1,
        created_at_step=1,
        expires_at_step=2,
        reason=PlacementReason.INITIAL,
        requests=(RequestPlacement("existing", (0,), 1.0, 100, False),),
    )
    request = SimpleNamespace(request_id="late")

    scheduler.on_new_request(request)

    late = scheduler._prepared_placement.for_request("late")
    assert late.gpu_layers == (0, 1)
    assert late.prefetch_distance == 1
    assert scheduler._locked_gpu_layers["late"] == (0, 1)


def test_shared_staging_rejects_overlapping_manual_prefetches() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._requests = {}
    scheduler._num_layers = 8
    placement = BatchPlacement(
        epoch=1,
        created_at_step=0,
        expires_at_step=1,
        reason=PlacementReason.INITIAL,
        requests=(
            RequestPlacement(
                request_id="request",
                gpu_layers=(0, 1, 2, 5, 6, 7),
                predicted_tbt_ms=1.0,
                gpu_bytes=100,
                violates_slo=False,
                prefetch_distance=2,
            ),
        ),
    )

    with pytest.raises(ValueError, match="prefetches overlap"):
        scheduler._physical_placement(placement)


def test_config_rejects_invalid_capacity() -> None:
    with pytest.raises(ValueError, match="gpu_capacity_bytes"):
        OrbitFlowConfig(num_layers=4, gpu_capacity_bytes=-1)


def test_planner_respects_maximum_prefetch_distance() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=8,
            gpu_capacity_bytes=700,
            max_prefetch_distance=2,
            solver_backend="search",
        )
    )

    placement = planner.plan(
        [profile("request")],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    assert placement.for_request("request").prefetch_distance <= 2


@pytest.mark.parametrize("backend", ["highs", "search"])
def test_uniform_zero_distance_keeps_all_requests_resident(backend: str) -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=800,
            solver_backend=backend,
            solver_timeout_ms=1_000,
            max_prefetch_distance=0,
            uniform_prefetch_distance=True,
        )
    )

    placement = planner.plan(
        [profile("a"), profile("b")],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    assert placement.solver_backend == backend
    assert all(request.prefetch_distance == 0 for request in placement.requests)
    assert all(request.num_gpu_layers == 4 for request in placement.requests)


def test_search_timeout_without_incumbent_stops_enumeration(monkeypatch) -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=8,
            gpu_capacity_bytes=1,
            solver_backend="search",
            solver_timeout_ms=1,
        )
    )
    request = profile("request", slo_ms=0.01)
    candidates = (planner._candidates(request),)
    clock = iter((0.0, 1.0))
    monkeypatch.setattr(
        "vllm.v1.orbitflow.solver_backends.time.perf_counter", lambda: next(clock)
    )
    token_time = Mock(side_effect=AssertionError("deadline was ignored"))
    monkeypatch.setattr(planner, "_token_time", token_time)

    problem = SolverProblem(
        config=planner.config,
        profiles=[request],
        candidates=candidates,
        deadline=0.5,
        token_time=planner._token_time,
        placement_window=planner._placement_window,
    )
    assert get_solver_backend("search").solve(problem).selection is None
    token_time.assert_not_called()


def test_request_wise_distance_beats_uniform_ablation() -> None:
    profiles = [
        RequestProfile("a", 100, 4, 0.1, 100),
        RequestProfile("b", 100, 4, 1.0, 100),
    ]
    common = dict(
        num_layers=4,
        gpu_capacity_bytes=500,
        solver_backend="search",
        max_prefetch_distance=7,
        max_slo_violations=2,
    )
    request_wise = OrbitFlowPlanner(OrbitFlowConfig(**common)).plan(
        profiles,
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )
    uniform = OrbitFlowPlanner(
        OrbitFlowConfig(**common, uniform_prefetch_distance=True)
    ).plan(
        profiles,
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    request_distances = {request.prefetch_distance for request in request_wise.requests}
    uniform_distances = {request.prefetch_distance for request in uniform.requests}
    assert request_distances == {1, 3}
    assert len(uniform_distances) == 1
    assert (
        request_wise.requests[0].predicted_tbt_ms < uniform.requests[0].predicted_tbt_ms
    )


@pytest.mark.parametrize("uniform", [False, True])
def test_highs_matches_exhaustive_reference_on_small_milp(uniform: bool) -> None:
    profiles = [
        RequestProfile("a", 17, 5.5, 0.4, 100, kv_growth_bytes_per_step=0.1),
        RequestProfile("b", 11, 4.0, 1.2, 100, kv_growth_bytes_per_step=0.2),
        RequestProfile("c", 19, 6.0, 0.7, 100, kv_growth_bytes_per_step=0.05),
    ]
    common = dict(
        num_layers=6,
        gpu_capacity_bytes=220,
        solver_timeout_ms=2_000,
        max_slo_violations=3,
        max_plan_steps=50,
        uniform_prefetch_distance=uniform,
        enable_pause_resume=False,
    )

    highs = OrbitFlowPlanner(OrbitFlowConfig(**common, solver_backend="highs")).plan(
        profiles, epoch=1, step=0, reason=PlacementReason.INITIAL
    )
    exhaustive = OrbitFlowPlanner(
        OrbitFlowConfig(**common, solver_backend="search")
    ).plan(profiles, epoch=1, step=0, reason=PlacementReason.INITIAL)

    assert highs.solver_backend == "highs"
    assert highs.solver_status == "optimal"
    assert highs.requests[0].predicted_tbt_ms == pytest.approx(
        exhaustive.requests[0].predicted_tbt_ms
    )
    assert highs.expires_at_step == exhaustive.expires_at_step
    assert highs.gpu_bytes <= common["gpu_capacity_bytes"]


@pytest.mark.parametrize("uniform", [False, True])
def test_highs_matches_randomized_exhaustive_objectives(uniform: bool) -> None:
    generator = random.Random(7 + int(uniform))
    for case in range(10):
        profiles = [
            RequestProfile(
                f"{case}-{request}",
                generator.randint(5, 20),
                generator.uniform(1, 8),
                generator.uniform(0.05, 2),
                100,
                deposit_ms=generator.uniform(0, 2),
                kv_growth_bytes_per_step=generator.uniform(0, 0.2),
            )
            for request in range(3)
        ]
        common = dict(
            num_layers=6,
            gpu_capacity_bytes=generator.randint(100, 250),
            solver_timeout_ms=2_000,
            max_slo_violations=3,
            max_plan_steps=50,
            uniform_prefetch_distance=uniform,
            enable_pause_resume=False,
        )
        highs_planner = OrbitFlowPlanner(
            OrbitFlowConfig(**common, solver_backend="highs")
        )
        search_planner = OrbitFlowPlanner(
            OrbitFlowConfig(**common, solver_backend="search")
        )
        highs = highs_planner._select(profiles)
        exhaustive = search_planner._select(profiles)

        assert (highs is None) == (exhaustive is None)
        if highs is not None and exhaustive is not None:
            assert highs[1] == pytest.approx(exhaustive[1])
            assert highs[2] == exhaustive[2]


def test_highs_uses_hierarchical_native_objectives(monkeypatch) -> None:
    import numpy as np
    from scipy.optimize._highspy import _core as highs

    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=10_000,
            solver_backend="highs",
            solver_timeout_ms=1_000,
            max_slo_violations=1,
        )
    )
    request = RequestProfile("request", 10, 1_000, 0.1, 2_000)
    native_highs = highs._Highs
    objectives = []
    options = {}

    class RecordingHighs:
        def __init__(self) -> None:
            self.inner = native_highs()

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def addLinearObjective(self, objective):
            objectives.append(
                {
                    "coefficients": np.asarray(objective.coefficients).copy(),
                    "priority": objective.priority,
                    "weight": objective.weight,
                    "abs_tolerance": objective.abs_tolerance,
                    "rel_tolerance": objective.rel_tolerance,
                }
            )
            return self.inner.addLinearObjective(objective)

        def setOptionValue(self, name, value):
            options[name] = value
            return self.inner.setOptionValue(name, value)

    monkeypatch.setattr(highs, "_Highs", RecordingHighs)

    placement = planner.plan([request], epoch=1, step=0, reason=PlacementReason.INITIAL)

    assert placement.solver_status == "optimal"
    assert len(objectives) == 2
    primary, secondary = objectives
    assert primary["priority"] == 2
    assert primary["weight"] == 1.0
    assert primary["abs_tolerance"] == pytest.approx(1e-6)
    assert primary["rel_tolerance"] == 0.0
    assert np.flatnonzero(primary["coefficients"]).size == 1
    assert primary["coefficients"].max() == 1.0
    assert secondary["priority"] == 1
    assert secondary["weight"] == 1.0
    assert secondary["abs_tolerance"] == 0.0
    assert secondary["rel_tolerance"] == 0.0
    assert np.flatnonzero(secondary["coefficients"]).size == 1
    assert secondary["coefficients"].min() == -1.0
    assert options["blend_multi_objectives"] is False
    assert options["time_limit"] > 0.0


@pytest.mark.parametrize("uniform", [False, True])
def test_highs_matches_gurobi_objectives_when_available(uniform: bool) -> None:
    pytest.importorskip("gurobipy")
    profiles = [
        RequestProfile("a", 17, 5.5, 0.4, 100, kv_growth_bytes_per_step=0.1),
        RequestProfile("b", 11, 4.0, 1.2, 100, kv_growth_bytes_per_step=0.2),
        RequestProfile("c", 19, 6.0, 0.7, 100, kv_growth_bytes_per_step=0.05),
    ]
    common = dict(
        num_layers=6,
        gpu_capacity_bytes=220,
        solver_timeout_ms=2_000,
        max_slo_violations=3,
        max_plan_steps=50,
        uniform_prefetch_distance=uniform,
        enable_pause_resume=False,
    )

    highs = OrbitFlowPlanner(OrbitFlowConfig(**common, solver_backend="highs")).plan(
        profiles, epoch=1, step=0, reason=PlacementReason.INITIAL
    )
    gurobi = OrbitFlowPlanner(OrbitFlowConfig(**common, solver_backend="gurobi")).plan(
        profiles, epoch=1, step=0, reason=PlacementReason.INITIAL
    )

    if gurobi.solver_backend != "gurobi":
        pytest.skip("Gurobi package is present but no usable license is available")
    assert gurobi.solver_status == "optimal"

    assert highs.requests[0].predicted_tbt_ms == pytest.approx(
        gurobi.requests[0].predicted_tbt_ms
    )
    assert highs.expires_at_step == gurobi.expires_at_step


def test_deepspeed_policy_keeps_no_permanent_kv_layers() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=0,
            planning_policy="deepspeed",
        )
    )

    placement = planner.plan(
        [profile("request")],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    request = placement.for_request("request")
    assert request.gpu_layers == ()
    assert request.prefetch_distance == 0
    assert not placement.paused_request_ids


def test_flexgen_policy_keeps_offline_distance_fixed() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=8,
            gpu_capacity_bytes=800,
            planning_policy="flexgen",
            fixed_prefetch_distance=3,
        )
    )

    first = planner.plan(
        [profile("short", kv_bytes=50)],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )
    second = planner.plan(
        [profile("long", kv_bytes=100)],
        epoch=2,
        step=10,
        reason=PlacementReason.BATCH_CHANGED,
    )

    assert first.for_request("short").prefetch_distance == 3
    assert second.for_request("long").prefetch_distance == 3
    assert (
        first.for_request("short").gpu_layers == second.for_request("long").gpu_layers
    )


def test_flexgen_plus_replans_only_at_batch_boundaries() -> None:
    controller = OrbitFlowController(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=600,
            planning_policy="flexgen_plus",
            max_prefetch_distance=3,
        )
    )
    first = controller.update([profile("a")], step=0)
    grown = controller.update([profile("a", kv_bytes=200)], step=1)
    changed = controller.update([profile("a", kv_bytes=200), profile("b")], step=2)

    assert grown.epoch == first.epoch
    assert changed.epoch > grown.epoch
    assert not changed.paused_request_ids


def test_dynamic_heuristic_replans_each_iteration_without_pause() -> None:
    controller = OrbitFlowController(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=600,
            planning_policy="dynamic_heuristic",
            max_prefetch_distance=3,
        )
    )
    first = controller.update([profile("a")], step=0)
    second = controller.update([profile("a", kv_bytes=200)], step=1)

    assert second.epoch > first.epoch
    assert not second.paused_request_ids


def test_dynamic_heuristic_defers_new_admission_instead_of_pausing_active() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=600,
            planning_policy="dynamic_heuristic",
            max_prefetch_distance=3,
        )
    )

    placement = planner.plan(
        [
            profile("active-a"),
            profile("active-b"),
            profile("new-c"),
            profile("new-d"),
        ],
        epoch=2,
        step=1,
        reason=PlacementReason.BATCH_CHANGED,
        protected_request_ids=frozenset({"active-a", "active-b"}),
    )

    assert not placement.paused_request_ids
    assert placement.admission_deferred_request_ids == ("new-d",)
    assert {request.request_id for request in placement.requests} == {
        "active-a",
        "active-b",
        "new-c",
    }


def test_slo_aware_policy_is_uniform_and_never_pauses() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=400,
            planning_policy="slo_aware",
            uniform_prefetch_distance=True,
            max_prefetch_distance=3,
            solver_backend="search",
        )
    )

    placement = planner.plan(
        [profile("a", slo_ms=0.1), profile("b", slo_ms=0.1)],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    assert len({request.prefetch_distance for request in placement.requests}) == 1
    assert not placement.paused_request_ids


def test_slo_aware_defers_new_request_that_breaks_batch_feasibility() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=4,
            gpu_capacity_bytes=300,
            planning_policy="slo_aware",
            uniform_prefetch_distance=True,
            max_prefetch_distance=3,
            solver_backend="search",
        )
    )

    placement = planner.plan(
        [profile("active"), profile("new")],
        epoch=2,
        step=1,
        reason=PlacementReason.BATCH_CHANGED,
        protected_request_ids=frozenset({"active"}),
    )

    assert not placement.paused_request_ids
    assert placement.admission_deferred_request_ids == ("new",)
    assert tuple(request.request_id for request in placement.requests) == ("active",)


def test_solver_provenance_tracks_the_accepted_incremental_plan() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(
            num_layers=2,
            gpu_capacity_bytes=70,
            planning_policy="slo_aware",
            uniform_prefetch_distance=True,
            solver_backend="highs",
            solver_timeout_ms=1_000,
            enable_pause_resume=False,
        )
    )
    profiles = [
        RequestProfile(f"request-{index}", 30, 1, 0.1, 10) for index in range(3)
    ]

    placement = planner.plan(
        profiles,
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )

    assert len(placement.requests) == 2
    assert placement.admission_deferred_request_ids == ("request-2",)
    assert placement.solver_backend == "highs"
    assert placement.solver_status == "optimal"
    assert placement.solver_attempts[-2:] == (
        ("highs", "highs_status_2"),
        ("capacity_fallback", "infeasible"),
    )


def test_scheduler_bounds_planner_batch_and_prioritizes_cpu_resume() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._max_num_seqs = 2
    scheduler._request_block_ids = {"running": [[1]]}
    scheduler._pause_depositing_request_ids = set()
    scheduler._cpu_paused_request_ids = {"paused"}
    scheduler._resume_requested_request_ids = set()
    scheduler._resume_confirming_request_ids = set()
    requests = [
        SimpleNamespace(request_id="running", status=RequestStatus.RUNNING),
        SimpleNamespace(request_id="waiting", status=RequestStatus.WAITING),
        SimpleNamespace(request_id="paused", status=RequestStatus.RUNNING),
    ]

    selected = scheduler._planning_requests(requests)

    assert [request.request_id for request in selected] == ["running", "paused"]


def test_scheduler_pause_detach_transitions_to_cpu_paused() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._pause_depositing_request_ids = {"r"}
    scheduler._cpu_paused_request_ids = set()
    scheduler._resume_requested_request_ids = set()
    scheduler._resume_confirming_request_ids = set()
    scheduler._resume_allocating_request_ids = set()
    scheduler._resume_confirming_request_ids = set()
    scheduler._request_block_ids = {"r": [[1], [2]]}
    scheduler._locked_gpu_layers = {"r": (0, 1)}
    scheduler._applying_migrations = {"r": ((0, 1), ())}
    scheduler._migration_cooldown = {"r"}
    scheduler._controller = Mock()
    scheduler._pause_generation = {"r": 1}
    scheduler._pause_num_computed_tokens = {"r": 17}
    # Engine output applied after the pause request advanced the victim.
    scheduler._requests = {"r": SimpleNamespace(num_computed_tokens=19)}

    scheduler.mark_pause_detached({"r": (2, 3)})

    assert scheduler._pause_depositing_request_ids == set()
    assert scheduler._cpu_paused_request_ids == {"r"}
    assert "r" not in scheduler._request_block_ids
    assert scheduler._locked_gpu_layers["r"] == ()
    assert scheduler._applying_migrations == {}
    scheduler._controller.record_runtime_event.assert_called_once_with(
        "blocks_freed",
        request_id="r",
        generation=1,
        num_computed_tokens=19,
        requested_num_computed_tokens=17,
        gpu_blocks_freed=2,
        staging_assignments_released=3,
    )

    # The detach-time extent, not the provisional pause-request value, is what
    # the resume guard compares against.
    assert scheduler._pause_num_computed_tokens["r"] == 19

    scheduler._resume_requested_request_ids.add("r")
    assert scheduler.take_resume_requests() == ("r",)
    assert scheduler._cpu_paused_request_ids == set()
    assert scheduler._resume_allocating_request_ids == {"r"}

    scheduler.mark_resume_allocated({"r": (4, 3, 19)})

    assert scheduler._resume_allocating_request_ids == set()
    scheduler._controller.record_runtime_event.assert_called_with(
        "restore_allocated",
        request_id="r",
        generation=1,
        num_computed_tokens=19,
        pause_num_computed_tokens=19,
        gpu_blocks_allocated=4,
        staging_assignments_allocated=3,
    )


def test_scheduler_resume_allocation_failure_returns_to_cpu_pause() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._cpu_paused_request_ids = set()
    scheduler._resume_allocating_request_ids = {"r"}
    scheduler._resume_confirming_request_ids = set()
    scheduler._pause_generation = {"r": 2}
    scheduler._request_block_ids = {}
    scheduler._locked_gpu_layers = {}
    scheduler._pause_num_computed_tokens = {"r": 31}
    scheduler._controller = Mock()

    scheduler.rollback_resume_allocation("r", "kv_allocation")

    assert scheduler._resume_allocating_request_ids == set()
    assert scheduler._cpu_paused_request_ids == {"r"}
    scheduler._controller.record_runtime_event.assert_called_once_with(
        "restore_allocation_failed",
        request_id="r",
        generation=2,
        num_computed_tokens=31,
        reason="kv_allocation",
    )


def test_scheduler_rollback_after_allocation_returns_to_cpu_pause() -> None:
    # A restore that already passed mark_resume_allocated is no longer in
    # _resume_allocating_request_ids. Rolling it back must still park it on CPU,
    # or it is tracked as neither resuming nor paused and the planner loses it.
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._cpu_paused_request_ids = set()
    scheduler._resume_allocating_request_ids = set()
    scheduler._resume_confirming_request_ids = set()
    scheduler._pause_generation = {"r": 2}
    scheduler._request_block_ids = {}
    scheduler._locked_gpu_layers = {}
    scheduler._pause_num_computed_tokens = {"r": 31}
    scheduler._controller = Mock()

    scheduler.rollback_resume_allocation("r", "restore_starvation")

    assert scheduler._cpu_paused_request_ids == {"r"}


def test_scheduler_rollback_ignores_an_unpaused_request() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._cpu_paused_request_ids = set()
    scheduler._resume_allocating_request_ids = set()
    scheduler._resume_confirming_request_ids = set()
    scheduler._pause_generation = {}
    scheduler._request_block_ids = {}
    scheduler._locked_gpu_layers = {}
    scheduler._pause_num_computed_tokens = {}
    scheduler._controller = Mock()

    scheduler.rollback_resume_allocation("never-paused", "restore_starvation")

    assert scheduler._cpu_paused_request_ids == set()
    scheduler._controller.record_runtime_event.assert_not_called()


def test_scheduler_rejects_resume_after_computed_token_reset() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._resume_allocating_request_ids = {"r"}
    scheduler._resume_confirming_request_ids = set()
    scheduler._pause_generation = {"r": 1}
    scheduler._pause_num_computed_tokens = {"r": 31}
    scheduler._controller = Mock()

    with pytest.raises(RuntimeError, match="changed num_computed_tokens"):
        scheduler.mark_resume_allocated({"r": (4, 3, 0)})

    assert scheduler._resume_allocating_request_ids == {"r"}


def test_scheduler_cancel_resume_does_not_create_phantom_retry() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._cpu_paused_request_ids = set()
    scheduler._resume_allocating_request_ids = {"missing"}
    scheduler._resume_confirming_request_ids = set()
    scheduler._resume_requested_request_ids = {"missing"}
    scheduler._resume_confirming_request_ids = {"missing"}
    scheduler._pause_generation = {"missing": 1}
    scheduler._pause_num_computed_tokens = {"missing": 23}
    scheduler._controller = Mock()

    scheduler.cancel_resume_allocation("missing", "missing_cpu_paused_request")

    assert scheduler._cpu_paused_request_ids == set()
    assert scheduler._resume_allocating_request_ids == set()
    assert scheduler._resume_requested_request_ids == set()


def test_scheduler_ignores_stale_pause_and_resume_worker_transactions() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._pause_depositing_request_ids = {"r"}
    scheduler._pause_generation = {"r": 2}
    scheduler._resume_requested_request_ids = {"r"}
    scheduler._resume_confirming_request_ids = {"r"}
    scheduler._completed_resume_request_ids = set()
    scheduler._migration_cooldown = set()
    scheduler._requests = {"r": SimpleNamespace(num_computed_tokens=41)}
    scheduler._controller = Mock()
    scheduler._mark_migration_ready = Mock()
    scheduler._release_ready_promotions = Mock()
    scheduler._update_profile = Mock()
    connector_output = SimpleNamespace(
        kv_connector_worker_meta=OrbitFlowWorkerMetadata(
            completed_deposit_transactions=(("r", 1),),
            executed_request_ids=("r",),
            executed_resume_transactions=(("r", 1),),
        )
    )

    scheduler.update_connector_output(connector_output)

    scheduler._mark_migration_ready.assert_not_called()
    assert scheduler._resume_requested_request_ids == {"r"}
    assert scheduler._completed_resume_request_ids == set()


def test_scheduler_commits_only_matching_resume_worker_transaction() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._pause_depositing_request_ids = set()
    scheduler._pause_generation = {"r": 2}
    scheduler._pause_num_computed_tokens = {"r": 40}
    scheduler._resume_requested_request_ids = {"r"}
    scheduler._resume_confirming_request_ids = {"r"}
    scheduler._completed_resume_request_ids = set()
    scheduler._migration_cooldown = set()
    scheduler._requests = {"r": SimpleNamespace(num_computed_tokens=41)}
    scheduler._controller = Mock()
    scheduler._mark_migration_ready = Mock()
    scheduler._release_ready_promotions = Mock()
    scheduler._update_profile = Mock()
    connector_output = SimpleNamespace(
        kv_connector_worker_meta=OrbitFlowWorkerMetadata(
            executed_request_ids=("r",),
            executed_resume_transactions=(("r", 2),),
        )
    )

    scheduler.update_connector_output(connector_output)

    assert scheduler._resume_requested_request_ids == set()
    assert scheduler._completed_resume_request_ids == {"r"}
    scheduler._controller.record_runtime_event.assert_called_once_with(
        "resumed",
        request_id="r",
        generation=2,
        resume_start_num_computed_tokens=40,
        num_computed_tokens=41,
    )


def test_core_resume_allocation_rollback_preserves_computed_tokens() -> None:
    scheduler = CoreScheduler.__new__(CoreScheduler)
    request = SimpleNamespace(
        request_id="r",
        status=RequestStatus.RUNNING,
        num_computed_tokens=47,
        num_preemptions=0,
    )
    scheduler.running = [request]
    scheduler._kv_reconfig_detached_requests = {}
    scheduler._kv_reconfig_restoring_req_ids = {"r"}
    scheduler._kv_reconfig_migrated_req_ids = {"r"}
    scheduler.kv_cache_manager = Mock()
    scheduler.connector = OrbitFlowConnector.__new__(OrbitFlowConnector)
    scheduler.connector.rollback_kv_cache_resume_allocation = Mock()

    scheduler._rollback_kv_cache_resume_allocation(request, "kv_allocation")

    assert scheduler.running == []
    assert scheduler._kv_reconfig_detached_requests == {"r": request}
    assert scheduler._kv_reconfig_restoring_req_ids == set()
    assert scheduler._kv_reconfig_migrated_req_ids == set()
    assert request.status == RequestStatus.RUNNING
    assert request.num_computed_tokens == 47
    assert request.num_preemptions == 0
    scheduler.kv_cache_manager.detach_request.assert_called_once_with("r")
    scheduler.connector.rollback_kv_cache_resume_allocation.assert_called_once_with(
        "r", "kv_allocation"
    )


def test_core_resume_rollback_fails_closed_when_detach_raises() -> None:
    scheduler = CoreScheduler.__new__(CoreScheduler)
    request = SimpleNamespace(
        request_id="r",
        status=RequestStatus.RUNNING,
        num_computed_tokens=47,
        num_preemptions=0,
    )
    scheduler.running = [request]
    scheduler._kv_reconfig_detached_requests = {}
    scheduler._kv_reconfig_restoring_req_ids = {"r"}
    scheduler._kv_reconfig_migrated_req_ids = {"r"}
    scheduler.kv_cache_manager = Mock()
    scheduler.kv_cache_manager.detach_request.side_effect = RuntimeError("injected")
    scheduler.connector = OrbitFlowConnector.__new__(OrbitFlowConnector)
    scheduler.connector.rollback_kv_cache_resume_allocation = Mock()

    with pytest.raises(RuntimeError, match="rollback detach failed"):
        scheduler._rollback_kv_cache_resume_allocation(request, "kv_allocation")

    assert scheduler.running == []
    assert scheduler._kv_reconfig_detached_requests == {"r": request}
    assert request.num_computed_tokens == 47
    assert request.num_preemptions == 0
    scheduler.connector.rollback_kv_cache_resume_allocation.assert_called_once_with(
        "r", "kv_allocation:detach_error"
    )


def test_pause_waits_for_residence_migration_block_table_commit() -> None:
    scheduler = OrbitFlowConnectorScheduler.__new__(OrbitFlowConnectorScheduler)
    scheduler._request_block_ids = {"r": [[1], [2]]}
    scheduler._locked_gpu_layers = {"r": (0,)}
    scheduler._applying_migrations = {"r": ((0,), (0, 1))}
    scheduler._pending_migrations = {}
    scheduler._migration_cooldown = set()
    scheduler._pause_after_migration_request_ids = {"r"}
    scheduler._pause_depositing_request_ids = set()
    scheduler._pause_generation = {}
    scheduler._pause_num_computed_tokens = {}
    scheduler._requests = {"r": SimpleNamespace(num_computed_tokens=33)}
    scheduler._controller = Mock()
    scheduler._prepared_placement = None
    scheduler._step = 7

    scheduler.update_migrated_block_ids({"r": ([10], [20])})

    assert scheduler._locked_gpu_layers["r"] == (0, 1)
    assert scheduler._request_block_ids["r"] == [[10], [20]]
    assert scheduler._pending_migrations["r"] == ()
    assert scheduler._pause_depositing_request_ids == {"r"}
    assert scheduler._pause_after_migration_request_ids == set()
    scheduler._controller.record_runtime_event.assert_called_once_with(
        "pause_requested",
        request_id="r",
        generation=1,
        step=7,
        num_computed_tokens=33,
        resident_layers=[0, 1],
        expected_d2h_bytes=0,
    )


def test_block_allocator_reuses_staging_across_layers() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(num_layers=2, gpu_capacity_bytes=20, solver_backend="search")
    )
    placement = planner.plan(
        [
            RequestProfile("a", 10, 1, 1, 3),
            RequestProfile("b", 10, 1, 0.1, 3),
        ],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )
    allocator = OrbitFlowBlockAllocator(
        num_gpu_blocks=8,
        num_staging_blocks=4,
    )

    block_plan = allocator.build_plan(
        placement,
        {"a": 2, "b": 2},
        num_layers=2,
    )

    assert block_plan.placement_epoch == placement.epoch
    offloaded_layers = [
        layer
        for layer in block_plan.layers
        if any(request.load for request in layer.requests)
    ]
    assert offloaded_layers
    for layer in offloaded_layers:
        staging_ids = [
            block_id
            for request in layer.requests
            for block_id in request.gpu_block_ids
            if request.load
        ]
        assert set(staging_ids) <= {4, 5, 6, 7}


def test_block_allocator_rejects_staging_overflow() -> None:
    planner = OrbitFlowPlanner(
        OrbitFlowConfig(num_layers=2, gpu_capacity_bytes=10, solver_backend="search")
    )
    placement = planner.plan(
        [
            RequestProfile(
                "request",
                kv_bytes_per_layer=10,
                compute_ms=1,
                transfer_ms_per_layer=1,
                tbt_slo_ms=10,
            )
        ],
        epoch=1,
        step=0,
        reason=PlacementReason.INITIAL,
    )
    allocator = OrbitFlowBlockAllocator(5, 2)

    with pytest.raises(MemoryError, match="staging blocks"):
        allocator.build_plan(placement, {"request": 3}, num_layers=2)
