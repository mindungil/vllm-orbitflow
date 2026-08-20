# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.orbitflow.config import get_orbitflow_extra_config
from vllm.v1.orbitflow.controller import OrbitFlowController
from vllm.v1.orbitflow.metadata import (
    OrbitFlowConnectorMetadata,
    OrbitFlowWorkerMetadata,
)
from vllm.v1.orbitflow.types import (
    BatchPlacement,
    OrbitFlowConfig,
    RequestPlacement,
    RequestProfile,
)
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


class OrbitFlowConnectorScheduler:
    """Scheduler-side placement and profiling state for OrbitFlow."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        extra_config = get_orbitflow_extra_config(vllm_config)
        self._planning_policy = str(extra_config.get("planning_policy", "orbitflow"))
        self._max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self._tensor_parallel_size = vllm_config.parallel_config.tensor_parallel_size
        self._kv_cache_config = kv_cache_config
        self._requests: dict[str, Request] = {}
        self._default_tbt_slo_ms = float(extra_config.get("tbt_slo_ms", 100.0))
        self._token_deposit_enabled = bool(
            extra_config.get("enable_token_deposit", False)
        )
        self._token_deposit_slo_ratio = float(
            extra_config.get("token_deposit_slo_ratio", 1.0)
        )
        if self._token_deposit_slo_ratio <= 0:
            raise ValueError("token_deposit_slo_ratio must be positive")
        self._compute_ms = float(extra_config.get("layer_compute_ms", 0.1))
        self._transfer_bandwidth = float(
            extra_config.get("transfer_bandwidth_gbps", 12.0)
        )
        if self._transfer_bandwidth <= 0:
            raise ValueError("transfer_bandwidth_gbps must be positive")

        num_layers = len(kv_cache_config.kv_cache_groups)
        self._layer_page_size_bytes = tuple(
            group.kv_cache_spec.page_size_bytes
            for group in kv_cache_config.kv_cache_groups
        )
        block_sizes = {
            group.kv_cache_spec.block_size for group in kv_cache_config.kv_cache_groups
        }
        if len(block_sizes) != 1:
            raise ValueError("OrbitFlow requires a uniform token block size")
        self._block_size = block_sizes.pop()
        packed_strides = {
            tensor.block_stride
            for tensor in kv_cache_config.kv_cache_tensors
            if tensor.block_stride
        }
        if len(packed_strides) > 1:
            raise ValueError(
                "OrbitFlow KV tensors must share one physical block stride"
            )
        # The global block pool allocates one complete physical stride for any
        # resident layer. Charging that stride is exact for GPU capacity and a
        # conservative upper bound for a layer transfer.
        self._page_size_bytes = (
            packed_strides.pop() if packed_strides else self._layer_page_size_bytes[0]
        )
        self._num_layers = num_layers
        coordinator_spec = kv_cache_config.coordinator_spec
        if coordinator_spec is None:
            raise ValueError("OrbitFlow requires a KV cache coordinator spec")
        coordinator_config = coordinator_spec.config
        self._initial_gpu_layers = tuple(
            range(int(coordinator_config["num_resident_layers"]))
        )
        self._default_prefetch_distance = int(extra_config.get("prefetch_distance", 2))
        if self._default_prefetch_distance < 0:
            raise ValueError("prefetch_distance must be non-negative")
        self._staging_capacity_blocks = int(coordinator_config["num_staging_blocks"])
        self._resident_capacity_blocks = kv_cache_config.num_blocks - int(
            coordinator_config["num_staging_blocks"]
        )

        self._step = 0
        self._request_block_ids: dict[str, list[list[int]]] = {}
        self._prepared_placement: BatchPlacement | None = None
        self._locked_gpu_layers: dict[str, tuple[int, ...]] = {}
        self._pending_migrations: dict[str, tuple[int, ...]] = {}
        self._ready_migrations: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        self._applying_migrations: dict[
            str, tuple[tuple[int, ...], tuple[int, ...]]
        ] = {}
        self._migration_cooldown: set[str] = set()
        self._held_request_ids: set[str] = set()
        self._pause_depositing_request_ids: set[str] = set()
        self._cpu_paused_request_ids: set[str] = set()
        self._resume_requested_request_ids: set[str] = set()
        self._resume_allocating_request_ids: set[str] = set()
        self._completed_resume_request_ids: set[str] = set()
        # Resumes handed to the core, still awaiting worker confirmation.
        # _resume_requested_request_ids is rebuilt from the CPU-paused set
        # every step and take_resume_requests() empties that set in the same
        # step, so it only lives for one step and cannot match a confirmation
        # that arrives later.
        self._resume_confirming_request_ids: set[str] = set()
        self._pause_after_migration_request_ids: set[str] = set()
        self._pause_generation: dict[str, int] = {}
        self._pause_num_computed_tokens: dict[str, int] = {}
        self._token_deposit_counts: dict[str, int] = {}
        self._profile_alpha = float(extra_config.get("profile_ewma_alpha", 0.2))
        if not 0 < self._profile_alpha <= 1:
            raise ValueError("profile_ewma_alpha must be in (0, 1]")
        self._min_migration_remaining_tokens = int(
            extra_config.get("min_migration_remaining_tokens", 32)
        )
        if self._min_migration_remaining_tokens < 0:
            raise ValueError("min_migration_remaining_tokens must be non-negative")
        self._measured_layer_ms: float | None = None
        self._measured_bandwidth_bytes_per_ms: float | None = None
        self._last_actual_tbt_ms: float | None = None
        self._last_logged_epoch = 0
        self._last_paused_request_ids: tuple[str, ...] = ()
        gpu_capacity_bytes = int(
            extra_config.get(
                "gpu_capacity_bytes",
                kv_cache_config.num_blocks * self._page_size_bytes,
            )
        )
        if gpu_capacity_bytes < 0:
            raise ValueError("gpu_capacity_bytes must be non-negative")
        self._controller = OrbitFlowController(
            OrbitFlowConfig(
                num_layers=num_layers,
                gpu_capacity_bytes=gpu_capacity_bytes,
                profile_mismatch_ratio=float(
                    extra_config.get("profile_mismatch_ratio", 0.2)
                ),
                max_slo_violations=int(extra_config.get("max_slo_violations", 0)),
                min_replan_interval_steps=int(
                    extra_config.get("min_replan_interval_steps", 8)
                ),
                solver_backend=str(extra_config.get("solver_backend", "gurobi")),
                solver_timeout_ms=int(extra_config.get("solver_timeout_ms", 20)),
                max_plan_steps=int(extra_config.get("max_plan_steps", 1000)),
                max_prefetch_distance=self._default_prefetch_distance,
                uniform_prefetch_distance=bool(
                    extra_config.get("uniform_prefetch_distance", False)
                ),
                async_planning=bool(extra_config.get("async_planning", True)),
                planner_trace_path=extra_config.get("planner_trace_path"),
                planning_policy=self._planning_policy,
                fixed_prefetch_distance=int(
                    extra_config.get("fixed_prefetch_distance", 1)
                ),
                enable_pause_resume=bool(extra_config.get("enable_pause_resume", True)),
            )
        )

    def close(self) -> None:
        self._controller.close()

    def _provisional_dirty_block_range(
        self,
        *,
        num_computed_tokens: int,
        num_scheduled_tokens: int,
        num_output_placeholders: int,
    ) -> tuple[int, int]:
        """Return blocks touched by the V1 step's optimistic token frontier.

        V1 corrects ``num_computed_tokens`` after speculative verification.
        OrbitFlow must nevertheless preserve every block written by the current
        step because async V1 may consume that provisional KV before the result
        is reconciled. Rejected tails are left stale and are made unreachable by
        V1's corrected sequence length, then overwritten by later token writes.

        During async scheduling, the scheduler can build this metadata before
        the worker has reconciled the preceding output. Its placeholder count
        bounds how far that worker-side correction can move the next write to
        the left, so include that reconciliation window in the D2H range.
        """
        earliest_write = max(num_computed_tokens - num_output_placeholders, 0)
        return (
            earliest_write // self._block_size,
            (num_computed_tokens + num_scheduled_tokens + self._block_size - 1)
            // self._block_size,
        )

    def build_connector_meta(self, scheduler_output) -> OrbitFlowConnectorMetadata:
        self._update_request_block_ids(scheduler_output)
        for req_id in (
            *scheduler_output.finished_req_ids,
            *(scheduler_output.preempted_req_ids or ()),
        ):
            self._locked_gpu_layers.pop(req_id, None)
            self._pending_migrations.pop(req_id, None)
            self._ready_migrations.pop(req_id, None)
            self._applying_migrations.pop(req_id, None)
            self._migration_cooldown.discard(req_id)
        placement = getattr(self, "_prepared_placement", None)
        self._prepared_placement = None
        if placement is None:
            profiles = self._build_profiles(scheduler_output)
            placement = self._controller.update(profiles, step=self._step)
        placement = self._physical_placement(placement)
        self._step += 1

        active_ids = set(scheduler_output.num_scheduled_tokens)
        if scheduler_output.finished_req_ids and not self._request_block_ids:
            # Persist completed evidence before TP worker teardown.  Some
            # multiprocess shutdowns can terminate EngineCore before the
            # connector close hook runs.  This remains a checkpoint rather
            # than a final close so later dynamic-arrival waves can append.
            self._controller.checkpoint_trace()
        # A pause deposit is driven by another runnable request's forward pass:
        # the victim itself must not execute another token merely to copy its
        # resident KV to CPU. Include it in connector metadata until every TP
        # rank has acknowledged the D2H transaction.
        deposit_ids = set(self._migration_deposit_layers())
        metadata_ids = active_ids | deposit_ids
        active_deposits = self._migration_deposit_layers(metadata_ids)
        worker_requests = [
            request
            for request in placement.requests
            if request.request_id in metadata_ids
        ]
        placement_ids = {request.request_id for request in worker_requests}
        for req_id in sorted(deposit_ids - placement_ids):
            worker_requests.append(
                RequestPlacement(
                    request_id=req_id,
                    gpu_layers=self._locked_gpu_layers.get(req_id, ()),
                    predicted_tbt_ms=0.0,
                    gpu_bytes=0,
                    violates_slo=False,
                    prefetch_distance=self._fit_prefetch_distance(
                        self._locked_gpu_layers.get(req_id, ()),
                        self._default_prefetch_distance,
                    ),
                )
            )
        active_placement = BatchPlacement(
            epoch=placement.epoch,
            created_at_step=placement.created_at_step,
            expires_at_step=placement.expires_at_step,
            reason=placement.reason,
            requests=tuple(worker_requests),
            paused_request_ids=placement.paused_request_ids,
            admission_deferred_request_ids=(placement.admission_deferred_request_ids),
            solver_backend=placement.solver_backend,
            solver_status=placement.solver_status,
            solver_attempts=placement.solver_attempts,
        )
        return OrbitFlowConnectorMetadata(
            placement=active_placement,
            request_block_ids={
                req_id: tuple(tuple(group) for group in groups)
                for req_id, groups in self._request_block_ids.items()
                if req_id in metadata_ids
            },
            released_request_ids=(
                set(scheduler_output.finished_req_ids)
                | set(scheduler_output.preempted_req_ids or ())
            ),
            migration_deposit_layers=active_deposits,
            pause_deposit_generations={
                req_id: self._pause_generation.get(req_id, 0)
                for req_id in active_deposits
            },
            resume_generations={
                req_id: self._pause_generation[req_id]
                for req_id in active_ids
                if req_id in self._resume_requested_request_ids
                and req_id in self._pause_generation
            },
            request_valid_prefix_blocks={
                req_id: request.num_computed_tokens // self._block_size
                for req_id in metadata_ids
                if (request := self._requests.get(req_id)) is not None
            },
            request_dirty_block_ranges={
                req_id: self._provisional_dirty_block_range(
                    num_computed_tokens=request.num_computed_tokens,
                    num_scheduled_tokens=num_scheduled_tokens,
                    num_output_placeholders=request.num_output_placeholders,
                )
                for req_id, num_scheduled_tokens in {
                    **{req_id: 0 for req_id in deposit_ids},
                    **scheduler_output.num_scheduled_tokens,
                }.items()
                if (request := self._requests.get(req_id)) is not None
            },
        )

    def prepare_requests(self, requests: list, step: int) -> BatchPlacement:
        all_requests = list(requests)
        self._ensure_pause_state(len(all_requests))
        requests = self._planning_requests(all_requests)
        profiles = []
        bytes_per_ms = self._measured_bandwidth_bytes_per_ms or (
            self._transfer_bandwidth * 1_000_000
        )
        layer_ms = self._measured_layer_ms or self._compute_ms
        for request in requests:
            self._requests[request.request_id] = request
            num_blocks = max(
                1,
                (request.num_tokens + self._block_size - 1) // self._block_size,
            )
            kv_bytes_per_layer = num_blocks * self._page_size_bytes
            params = request.kv_transfer_params or {}
            tbt_slo_ms = self._effective_tbt_slo_ms(
                float(
                    params.get(
                        "orbitflow_tbt_slo_ms",
                        self._default_tbt_slo_ms,
                    )
                )
            )
            profiles.append(
                RequestProfile(
                    request_id=request.request_id,
                    kv_bytes_per_layer=kv_bytes_per_layer,
                    compute_ms=layer_ms * self._num_layers,
                    transfer_ms_per_layer=kv_bytes_per_layer / bytes_per_ms,
                    tbt_slo_ms=tbt_slo_ms,
                    deposit_ms=self._deposit_ms(request.request_id, tbt_slo_ms, params),
                    kv_growth_bytes_per_step=(self._page_size_bytes / self._block_size),
                )
            )
        placement = self._controller.update(
            profiles,
            step=step,
            actual_tbt_ms=self._last_actual_tbt_ms,
            # Only an in-progress D2H/H2D transaction is pinned. Ordinary
            # admitted decode requests remain eligible paper-style victims.
            protected_request_ids=frozenset(
                self._pause_depositing_request_ids | self._resume_requested_request_ids
            ).intersection(profile.request_id for profile in profiles),
        )
        planned_ids = {profile.request_id for profile in profiles}
        omitted_cpu_paused = tuple(
            request.request_id
            for request in all_requests
            if request.request_id in self._cpu_paused_request_ids
            and request.request_id not in planned_ids
        )
        omitted_waiting = tuple(
            request.request_id
            for request in all_requests
            if request.request_id not in planned_ids
            and request.request_id not in self._cpu_paused_request_ids
            and request.request_id not in self._pause_depositing_request_ids
            and request.status != RequestStatus.RUNNING
            and not RequestStatus.is_finished(request.status)
        )
        placement = BatchPlacement(
            epoch=placement.epoch,
            created_at_step=placement.created_at_step,
            expires_at_step=placement.expires_at_step,
            reason=placement.reason,
            requests=placement.requests,
            paused_request_ids=tuple(
                dict.fromkeys((*placement.paused_request_ids, *omitted_cpu_paused))
            ),
            admission_deferred_request_ids=tuple(
                dict.fromkeys(
                    (*placement.admission_deferred_request_ids, *omitted_waiting)
                )
            ),
            solver_backend=placement.solver_backend,
            solver_status=placement.solver_status,
            solver_attempts=placement.solver_attempts,
        )
        physical = self._enforce_physical_capacity(self._physical_placement(placement))
        held_request_ids = set(
            (*physical.paused_request_ids, *physical.admission_deferred_request_ids)
        )
        self._held_request_ids = held_request_ids
        # A pause deposit rides another request's forward pass. If no other
        # request will execute, the D2H can never complete, the victim never
        # reaches the CPU-paused set, and the engine schedules empty batches
        # forever. Keep such a victim running instead.
        carriers = (
            {request.request_id for request in physical.requests}
            - set(physical.paused_request_ids)
            - self._pause_depositing_request_ids
        )
        for req_id in physical.paused_request_ids:
            if not carriers:
                logger.warning(
                    "OrbitFlow keeping %s running: no request can carry its "
                    "pause deposit",
                    req_id,
                )
                self._held_request_ids.discard(req_id)
                continue
            if (
                req_id in self._request_block_ids
                and req_id not in self._pause_depositing_request_ids
                and req_id not in self._cpu_paused_request_ids
            ):
                # Never overwrite an in-flight residence migration. Its D2H
                # completion and block-table rewrite must become visible on
                # every TP rank before a full pause snapshots the request.
                if (
                    req_id in self._pending_migrations
                    or req_id in self._ready_migrations
                    or req_id in self._applying_migrations
                ):
                    self._pause_after_migration_request_ids.add(req_id)
                else:
                    self._start_pause_deposit(req_id, step)

        selected_ids = {request.request_id for request in physical.requests}
        self._resume_requested_request_ids = self._cpu_paused_request_ids & selected_ids
        for request in physical.requests:
            req_id = request.request_id
            if req_id in self._cpu_paused_request_ids:
                # Resume allocates a fresh full block table in the core. The
                # worker then force-loads it from the retained CPU backing;
                # this is not an in-place residence migration.
                self._locked_gpu_layers[req_id] = request.gpu_layers
                continue
            current = self._locked_gpu_layers.setdefault(req_id, request.gpu_layers)
            pending = self._pending_migrations.get(req_id)
            if (
                req_id not in held_request_ids
                and pending is None
                and req_id not in self._ready_migrations
                and req_id not in self._migration_cooldown
                and current != request.gpu_layers
            ):
                tracked = self._requests.get(req_id)
                if tracked is not None and not self._migration_has_decode_budget(
                    tracked
                ):
                    continue
                desired = request.gpu_layers
                # Split a layer-set swap into a demotion-only phase followed
                # by a promotion-only phase. This gives the worker a complete
                # scheduler step to deposit the old pages before any new
                # permanent pages replace their block-table entries.
                target = self._migration_phase(current, desired)
                self._pending_migrations[req_id] = target
                logger.info(
                    "OrbitFlow scheduling residence migration for %s: %s -> %s%s",
                    req_id,
                    current,
                    target,
                    " (phased)" if target != desired else "",
                )

        # A promotion can need blocks that are still occupied by a demotion
        # from the same replan. Release promotion-only migrations only after
        # every pending demotion has crossed its D2H deposit barrier, so the
        # core scheduler receives the whole rebalance as one atomic batch.
        self._release_ready_promotions()

        locked_requests = []
        for request in physical.requests:
            current = self._locked_gpu_layers[request.request_id]
            locked_requests.append(
                RequestPlacement(
                    request_id=request.request_id,
                    gpu_layers=current,
                    predicted_tbt_ms=request.predicted_tbt_ms,
                    gpu_bytes=request.gpu_bytes,
                    violates_slo=request.violates_slo,
                    # A residence migration lands over several steps, so the
                    # locked layers here can still be the pre-migration set
                    # while the distance comes from the new plan. The shared
                    # staging pool rejects that pair, so fit the distance to
                    # the residence actually installed.
                    prefetch_distance=self._fit_prefetch_distance(
                        current, request.prefetch_distance
                    ),
                )
            )
        self._prepared_placement = BatchPlacement(
            epoch=physical.epoch,
            created_at_step=physical.created_at_step,
            expires_at_step=physical.expires_at_step,
            reason=physical.reason,
            requests=tuple(locked_requests),
            paused_request_ids=physical.paused_request_ids,
            admission_deferred_request_ids=(physical.admission_deferred_request_ids),
            solver_backend=physical.solver_backend,
            solver_status=physical.solver_status,
            solver_attempts=physical.solver_attempts,
        )
        if self._prepared_placement.epoch != getattr(self, "_last_logged_epoch", 0):
            self._last_logged_epoch = self._prepared_placement.epoch
            logger.info(
                "OrbitFlow placement epoch=%d predicted_tbt_ms=%.3f "
                "requests=%s paused=%s token_deposits=%s",
                self._prepared_placement.epoch,
                max(
                    (
                        request.predicted_tbt_ms
                        for request in self._prepared_placement.requests
                    ),
                    default=0.0,
                ),
                [
                    (
                        request.request_id,
                        request.num_gpu_layers,
                        request.prefetch_distance,
                    )
                    for request in self._prepared_placement.requests
                ],
                self._prepared_placement.paused_request_ids,
                {
                    request.request_id: getattr(self, "_token_deposit_counts", {}).get(
                        request.request_id, 0
                    )
                    for request in self._prepared_placement.requests
                },
            )
        deferred_changed = physical.admission_deferred_request_ids != getattr(
            self, "_last_admission_deferred_request_ids", ()
        )
        if deferred_changed:
            self._last_admission_deferred_request_ids = (
                physical.admission_deferred_request_ids
            )
        if physical.admission_deferred_request_ids and deferred_changed:
            logger.info(
                "OrbitFlow admission-deferred requests at step %d: %s",
                step,
                physical.admission_deferred_request_ids,
            )
        paused_changed = physical.paused_request_ids != getattr(
            self, "_last_paused_request_ids", ()
        )
        if paused_changed:
            self._last_paused_request_ids = physical.paused_request_ids
        if physical.paused_request_ids and paused_changed:
            logger.info(
                "OrbitFlow paused requests at step %d: %s",
                step,
                physical.paused_request_ids,
            )
        return self._prepared_placement

    def _ensure_pause_state(self, request_count: int = 1) -> None:
        # Several scheduler unit tests construct this class with ``__new__``
        # to isolate one transition. Keep the transaction state lazy-safe for
        # those focused fixtures as well as for old serialized test doubles.
        if not hasattr(self, "_max_num_seqs"):
            self._max_num_seqs = max(request_count, 1)
        if not hasattr(self, "_pause_depositing_request_ids"):
            self._pause_depositing_request_ids = set()
        if not hasattr(self, "_cpu_paused_request_ids"):
            self._cpu_paused_request_ids = set()
        if not hasattr(self, "_resume_requested_request_ids"):
            self._resume_requested_request_ids = set()
        if not hasattr(self, "_resume_allocating_request_ids"):
            self._resume_allocating_request_ids = set()
        if not hasattr(self, "_completed_resume_request_ids"):
            self._completed_resume_request_ids = set()
        if not hasattr(self, "_resume_confirming_request_ids"):
            self._resume_confirming_request_ids = set()
        if not hasattr(self, "_pause_generation"):
            self._pause_generation = {}
        if not hasattr(self, "_pause_num_computed_tokens"):
            self._pause_num_computed_tokens = {}
        if not hasattr(self, "_pause_after_migration_request_ids"):
            self._pause_after_migration_request_ids = set()
        if not hasattr(self, "_resume_allocating_request_ids"):
            self._resume_allocating_request_ids = set()

    def _start_pause_deposit(self, req_id: str, step: int) -> None:
        current = self._locked_gpu_layers.get(req_id, ())
        if not current or req_id in self._pause_depositing_request_ids:
            return
        self._pending_migrations[req_id] = ()
        self._pause_depositing_request_ids.add(req_id)
        self._pause_after_migration_request_ids.discard(req_id)
        generation = self._pause_generation.get(req_id, 0) + 1
        self._pause_generation[req_id] = generation
        tracked = self._requests.get(req_id)
        # Provisional only. Engine output for the step already in flight has
        # not been applied yet, so this can lag the victim's real progress.
        # mark_pause_detached() re-reads the authoritative value once the D2H
        # transaction has completed on every rank.
        num_computed_tokens = int(getattr(tracked, "num_computed_tokens", 0))
        self._pause_num_computed_tokens[req_id] = num_computed_tokens
        groups = self._request_block_ids.get(req_id, ())
        expected_d2h_bytes = self._request_layer_bytes(groups, current)
        self._controller.record_runtime_event(
            "pause_requested",
            request_id=req_id,
            generation=generation,
            step=step,
            num_computed_tokens=num_computed_tokens,
            resident_layers=list(current),
            expected_d2h_bytes=expected_d2h_bytes,
        )
        logger.info(
            "OrbitFlow starting full pause deposit for %s: %s -> CPU",
            req_id,
            current,
        )

    def _planning_requests(self, requests: list) -> list:
        """Bound the MILP to requests that can occupy this V1 batch.

        Running requests keep their scheduler order. CPU-paused requests get
        resume priority over new arrivals, and waiting requests fill only
        physically available sequence slots. Requests in a pause D2H
        transaction still consume a slot until their GPU blocks are detached.
        """
        by_id = {request.request_id: request for request in requests}
        physical_ids = [
            request.request_id
            for request in requests
            if request.request_id in self._request_block_ids
        ]
        active = [
            by_id[req_id]
            for req_id in physical_ids
            if req_id not in self._pause_depositing_request_ids
        ]
        slots = max(self._max_num_seqs - len(physical_ids), 0)
        resumable = [
            request
            for request in requests
            if request.request_id in self._cpu_paused_request_ids
        ]
        waiting = [
            request
            for request in requests
            # A RUNNING request without registered blocks is one V1 preempted
            # and has not rescheduled yet. It is absent from ``active``, so
            # excluding it here would make it invisible to the planner and the
            # engine would schedule empty batches forever.
            if request.request_id not in self._cpu_paused_request_ids
            and request.request_id not in self._request_block_ids
            and request.request_id not in self._pause_depositing_request_ids
            and not RequestStatus.is_finished(request.status)
        ]
        return [*active, *resumable[:slots], *waiting[: max(slots - len(resumable), 0)]]

    def _fit_prefetch_distance(self, gpu_layers: tuple[int, ...], distance: int) -> int:
        """Clamp a prefetch distance to what one residence can service.

        A layer's prefetch occupies the shared staging pool from
        ``target - distance`` until that layer is consumed, so two consecutive
        offloaded layers must be more than ``distance`` apart.
        """
        num_layers = getattr(self, "_num_layers", 0)
        resident = set(gpu_layers)
        offloaded = [layer for layer in range(num_layers) if layer not in resident]
        if len(offloaded) < 2:
            return distance
        min_gap = min(
            target - previous
            for previous, target in zip(offloaded, offloaded[1:], strict=False)
        )
        return max(0, min(distance, min_gap - 1))

    def _migration_has_decode_budget(self, request) -> bool:
        output_tokens = getattr(request, "num_output_tokens", 0)
        if output_tokens <= 0:
            return True
        remaining = request.max_tokens - output_tokens
        return remaining >= getattr(self, "_min_migration_remaining_tokens", 0)

    @staticmethod
    def _migration_phase(
        current: tuple[int, ...], desired: tuple[int, ...]
    ) -> tuple[int, ...]:
        desired_set = set(desired)
        demoted = set(current) - desired_set
        promoted = desired_set - set(current)
        if demoted and promoted:
            return tuple(layer for layer in current if layer in desired_set)
        return desired

    def update_connector_output(self, connector_output) -> None:
        metadata = connector_output.kv_connector_worker_meta
        if isinstance(metadata, OrbitFlowWorkerMetadata):
            self._update_profile(metadata)
            for req_id, generation in metadata.completed_deposit_transactions:
                if (
                    req_id in self._pause_depositing_request_ids
                    and generation != self._pause_generation.get(req_id)
                ):
                    logger.warning(
                        "Ignoring stale OrbitFlow pause completion for %s "
                        "generation %d (current %s)",
                        req_id,
                        generation,
                        self._pause_generation.get(req_id),
                    )
                    continue
                self._mark_migration_ready(req_id)
            self._migration_cooldown.difference_update(metadata.executed_request_ids)
            completed_resumes = {
                req_id
                for req_id, generation in metadata.executed_resume_transactions
                if req_id in self._resume_confirming_request_ids
                and generation == self._pause_generation.get(req_id)
            }
            self._resume_confirming_request_ids.difference_update(completed_resumes)
            self._resume_requested_request_ids.difference_update(completed_resumes)
            self._completed_resume_request_ids.update(completed_resumes)
            for req_id in completed_resumes:
                self._controller.record_runtime_event(
                    "resumed",
                    request_id=req_id,
                    generation=self._pause_generation.get(req_id, 0),
                    resume_start_num_computed_tokens=(
                        self._pause_num_computed_tokens.get(req_id, 0)
                    ),
                    num_computed_tokens=int(
                        getattr(self._requests.get(req_id), "num_computed_tokens", 0)
                    ),
                )
            self._release_ready_promotions()

    def is_pause_detach(self, request_id: str) -> bool:
        return request_id in self._pause_depositing_request_ids

    def mark_pause_detached(self, freed_blocks: dict[str, tuple[int, int]]) -> None:
        for req_id, (resident_blocks, staging_blocks) in freed_blocks.items():
            if req_id not in self._pause_depositing_request_ids:
                continue
            self._pause_depositing_request_ids.remove(req_id)
            self._cpu_paused_request_ids.add(req_id)
            self._request_block_ids.pop(req_id, None)
            self._locked_gpu_layers[req_id] = ()
            self._applying_migrations.pop(req_id, None)
            self._migration_cooldown.discard(req_id)
            requested_tokens = self._pause_num_computed_tokens.get(req_id, 0)
            # The deposited KV covers everything written before the D2H, which
            # includes tokens the in-flight step contributed after the pause was
            # requested. Anchor the resume guard here so it only fires on drift
            # that happens once the KV already lives on the host.
            tracked = getattr(self, "_requests", {}).get(req_id)
            deposited_tokens = (
                int(tracked.num_computed_tokens)
                if tracked is not None
                else requested_tokens
            )
            self._pause_num_computed_tokens[req_id] = deposited_tokens
            self._controller.record_runtime_event(
                "blocks_freed",
                request_id=req_id,
                generation=self._pause_generation.get(req_id, 0),
                num_computed_tokens=deposited_tokens,
                requested_num_computed_tokens=requested_tokens,
                gpu_blocks_freed=resident_blocks,
                staging_assignments_released=staging_blocks,
            )

    def take_resume_requests(self) -> tuple[str, ...]:
        ready = self._cpu_paused_request_ids & self._resume_requested_request_ids
        self._cpu_paused_request_ids.difference_update(ready)
        self._resume_allocating_request_ids.update(ready)
        self._resume_confirming_request_ids.update(ready)
        ordered = tuple(sorted(ready))
        for req_id in ordered:
            self._controller.record_runtime_event(
                "restore_requested",
                request_id=req_id,
                generation=self._pause_generation.get(req_id, 0),
                num_computed_tokens=self._pause_num_computed_tokens.get(req_id, 0),
                resident_layers=list(self._locked_gpu_layers.get(req_id, ())),
            )
        return ordered

    def mark_resume_allocated(
        self, allocations: dict[str, tuple[int, int, int]]
    ) -> None:
        """Commit CPU-paused -> restoring only after KV allocation succeeds."""
        for req_id, (_, _, num_computed_tokens) in allocations.items():
            if req_id not in self._resume_allocating_request_ids:
                continue
            paused_tokens = self._pause_num_computed_tokens.get(req_id, 0)
            if num_computed_tokens != paused_tokens:
                raise RuntimeError(
                    "OrbitFlow resume changed num_computed_tokens before restore: "
                    f"request={req_id}, paused={paused_tokens}, "
                    f"restore={num_computed_tokens}"
                )
        for req_id, (
            resident_blocks,
            staging_blocks,
            num_computed_tokens,
        ) in allocations.items():
            if req_id not in self._resume_allocating_request_ids:
                continue
            paused_tokens = self._pause_num_computed_tokens.get(req_id, 0)
            self._resume_allocating_request_ids.remove(req_id)
            self._controller.record_runtime_event(
                "restore_allocated",
                request_id=req_id,
                generation=self._pause_generation.get(req_id, 0),
                num_computed_tokens=num_computed_tokens,
                pause_num_computed_tokens=paused_tokens,
                gpu_blocks_allocated=resident_blocks,
                staging_assignments_allocated=staging_blocks,
            )

    def rollback_resume_allocation(self, request_id: str, reason: str) -> None:
        """Fail closed without losing the detached KV or computed-token state.

        The core can roll back either an in-flight allocation or a restore that
        already passed ``mark_resume_allocated``. Both must return to the
        CPU-paused set, otherwise the request is tracked as neither resuming nor
        paused and the planner stops seeing it.
        """
        if (
            request_id not in self._resume_allocating_request_ids
            and request_id not in self._pause_generation
        ):
            return
        self._resume_allocating_request_ids.discard(request_id)
        self._resume_confirming_request_ids.discard(request_id)
        self._cpu_paused_request_ids.add(request_id)
        # The core detached the request, so its GPU blocks are gone. Mirror
        # mark_pause_detached here; leaving the block ids behind would list the
        # request as both resident and CPU-paused when the next batch is planned.
        self._request_block_ids.pop(request_id, None)
        self._locked_gpu_layers[request_id] = ()
        self._controller.record_runtime_event(
            "restore_allocation_failed",
            request_id=request_id,
            generation=self._pause_generation.get(request_id, 0),
            num_computed_tokens=self._pause_num_computed_tokens.get(request_id, 0),
            reason=reason,
        )

    def cancel_resume_allocation(self, request_id: str, reason: str) -> None:
        """Drop a stale core resume without creating a phantom retry."""
        self._resume_allocating_request_ids.discard(request_id)
        self._resume_confirming_request_ids.discard(request_id)
        self._cpu_paused_request_ids.discard(request_id)
        self._resume_requested_request_ids.discard(request_id)
        self._controller.record_runtime_event(
            "restore_cancelled",
            request_id=request_id,
            generation=self._pause_generation.get(request_id, 0),
            num_computed_tokens=self._pause_num_computed_tokens.get(request_id, 0),
            reason=reason,
        )

    def take_completed_resumes(self) -> set[str]:
        completed = set(self._completed_resume_request_ids)
        self._completed_resume_request_ids.clear()
        return completed

    def _release_ready_promotions(self) -> None:
        has_pending_demotion = any(
            set(self._locked_gpu_layers.get(req_id, ())) - set(target)
            for req_id, target in self._pending_migrations.items()
        )
        if has_pending_demotion:
            return
        held: set[str] = getattr(self, "_held_request_ids", set())
        capacity = getattr(self, "_resident_capacity_blocks", None)
        available = (
            None
            if capacity is None
            else max(capacity - self._resident_blocks_in_use(), 0)
        )
        promotion_ids = tuple(self._pending_migrations)
        for req_id in promotion_ids:
            if req_id in held:
                continue
            required = 0
            if available is not None:
                required = self._promotion_blocks_required(req_id)
                if required > available:
                    continue
            self._mark_migration_ready(req_id)
            if available is not None:
                available -= required

    def _resident_blocks_in_use(self) -> int:
        total = 0
        for req_id, groups in self._request_block_ids.items():
            for layer in self._locked_gpu_layers.get(req_id, ()):
                if layer < len(groups):
                    total += len(groups[layer])
        return total

    def _promotion_blocks_required(self, request_id: str) -> int:
        target = self._pending_migrations.get(request_id, ())
        current = set(self._locked_gpu_layers.get(request_id, ()))
        groups = self._request_block_ids.get(request_id, ())
        return sum(
            len(groups[layer]) for layer in set(target) - current if layer < len(groups)
        )

    def _mark_migration_ready(self, request_id: str) -> None:
        target = self._pending_migrations.pop(request_id, None)
        if target is None:
            return
        current = self._locked_gpu_layers.get(request_id, ())
        self._ready_migrations[request_id] = (current, target)
        if (
            request_id in getattr(self, "_pause_depositing_request_ids", set())
            and not target
        ):
            self._controller.record_runtime_event(
                "deposit_complete",
                request_id=request_id,
                generation=getattr(self, "_pause_generation", {}).get(request_id, 0),
                num_computed_tokens=getattr(self, "_pause_num_computed_tokens", {}).get(
                    request_id, 0
                ),
                resident_layers=list(current),
                expected_d2h_bytes=(
                    self._request_layer_bytes(groups, current)
                    if (groups := self._request_block_ids.get(request_id, ()))
                    else 0
                ),
                tp_world_size=getattr(self, "_tensor_parallel_size", 1),
                tp_ack_count=getattr(self, "_tensor_parallel_size", 1),
            )
        logger.info(
            "OrbitFlow deposit complete for %s: %s -> %s",
            request_id,
            current,
            target,
        )

    def _update_profile(self, metadata: OrbitFlowWorkerMetadata) -> None:
        alpha = self._profile_alpha
        if metadata.compute_layers and metadata.compute_ms > 0:
            sample = metadata.compute_ms / metadata.compute_layers
            self._measured_layer_ms = (
                sample
                if self._measured_layer_ms is None
                else alpha * sample + (1 - alpha) * self._measured_layer_ms
            )
        transfer_ms = metadata.h2d_ms + metadata.d2h_ms
        transfer_bytes = metadata.h2d_bytes + metadata.d2h_bytes
        if transfer_ms > 0 and transfer_bytes > 0:
            sample = transfer_bytes / transfer_ms
            self._measured_bandwidth_bytes_per_ms = (
                sample
                if self._measured_bandwidth_bytes_per_ms is None
                else alpha * sample
                + (1 - alpha) * self._measured_bandwidth_bytes_per_ms
            )
        if self._measured_layer_ms is not None:
            self._last_actual_tbt_ms = (
                self._measured_layer_ms * self._num_layers + transfer_ms
            )

    def _request_layer_bytes(
        self,
        groups: tuple[tuple[int, ...], ...] | list[list[int]],
        layers: tuple[int, ...],
    ) -> int:
        page_sizes = getattr(self, "_layer_page_size_bytes", ())
        fallback = getattr(self, "_page_size_bytes", 0)
        return sum(
            len(groups[layer])
            * (page_sizes[layer] if layer < len(page_sizes) else fallback)
            for layer in layers
            if layer < len(groups)
        )

    def take_ready_migrations(
        self,
        available_blocks: int | None = None,
        in_flight_request_ids: frozenset[str] = frozenset(),
    ) -> dict[str, tuple[tuple[int, ...], tuple[int, ...]]]:
        fenced = set(self._ready_migrations).intersection(in_flight_request_ids)
        self._fenced_migration_request_ids = fenced
        eligible = {
            req_id: migration
            for req_id, migration in self._ready_migrations.items()
            if req_id not in fenced
        }
        if available_blocks is None:
            self._ready_migrations = {
                req_id: self._ready_migrations[req_id] for req_id in fenced
            }
            self._applying_migrations = eligible
            return eligible

        # The scheduler-side resident-capacity model intentionally excludes
        # allocator details such as cached-but-evictable blocks. Revalidate
        # against the V1 block pool immediately before migration. The
        # coordinator releases every selected demotion before allocating any
        # selected promotion, so demotion capacity can be counted atomically.
        selected = {}
        remaining = {}
        for req_id, migration in eligible.items():
            current, target = migration
            freed = self._migration_blocks_freed(req_id, current, target)
            required = self._migration_blocks_required(req_id, current, target)
            if required <= freed:
                selected[req_id] = migration
                available_blocks += freed - required
            else:
                remaining[req_id] = migration
        for req_id, migration in remaining.items():
            current, target = migration
            freed = self._migration_blocks_freed(req_id, current, target)
            required = self._migration_blocks_required(req_id, current, target)
            net_required = required - freed
            if net_required <= available_blocks:
                selected[req_id] = migration
                available_blocks -= net_required

        self._ready_migrations = {
            **{req_id: self._ready_migrations[req_id] for req_id in fenced},
            **{
                req_id: migration
                for req_id, migration in remaining.items()
                if req_id not in selected
            },
        }
        self._applying_migrations = selected
        return selected

    def take_fenced_migration_request_ids(self) -> tuple[str, ...]:
        fenced = tuple(sorted(getattr(self, "_fenced_migration_request_ids", ())))
        self._fenced_migration_request_ids = set()
        return fenced

    def _migration_blocks_required(
        self,
        request_id: str,
        current: tuple[int, ...],
        target: tuple[int, ...],
    ) -> int:
        groups = self._request_block_ids.get(request_id, ())
        return sum(
            len(groups[layer])
            for layer in set(target) - set(current)
            if layer < len(groups)
        )

    def _migration_blocks_freed(
        self,
        request_id: str,
        current: tuple[int, ...],
        target: tuple[int, ...],
    ) -> int:
        groups = self._request_block_ids.get(request_id, ())
        return sum(
            len(groups[layer])
            for layer in set(current) - set(target)
            if layer < len(groups)
        )

    def update_migrated_block_ids(
        self, request_block_ids: dict[str, tuple[list[int], ...]]
    ) -> None:
        """Synchronize connector block tables after core-side migration."""
        for req_id, groups in request_block_ids.items():
            self._request_block_ids[req_id] = [list(group) for group in groups]
        applying = getattr(self, "_applying_migrations", {})
        for req_id, (_, target) in applying.items():
            self._locked_gpu_layers[req_id] = target
            self._migration_cooldown.add(req_id)
            if req_id in getattr(self, "_pause_after_migration_request_ids", set()):
                self._start_pause_deposit(req_id, self._step)
        placement = getattr(self, "_prepared_placement", None)
        if placement is not None and applying:
            self._prepared_placement = BatchPlacement(
                epoch=placement.epoch,
                created_at_step=placement.created_at_step,
                expires_at_step=placement.expires_at_step,
                reason=placement.reason,
                requests=tuple(
                    RequestPlacement(
                        request_id=request.request_id,
                        gpu_layers=applying.get(
                            request.request_id,
                            ((), request.gpu_layers),
                        )[1],
                        predicted_tbt_ms=request.predicted_tbt_ms,
                        gpu_bytes=request.gpu_bytes,
                        violates_slo=request.violates_slo,
                        prefetch_distance=self._fit_prefetch_distance(
                            applying.get(
                                request.request_id,
                                ((), request.gpu_layers),
                            )[1],
                            request.prefetch_distance,
                        ),
                    )
                    for request in placement.requests
                ),
                paused_request_ids=placement.paused_request_ids,
                admission_deferred_request_ids=(
                    placement.admission_deferred_request_ids
                ),
                solver_backend=placement.solver_backend,
                solver_status=placement.solver_status,
                solver_attempts=placement.solver_attempts,
            )
        self._applying_migrations = {}

    def _migration_deposit_layers(
        self, active_request_ids: set[str] | None = None
    ) -> dict[str, tuple[int, ...]]:
        deposits = {}
        for req_id, target in self._pending_migrations.items():
            if active_request_ids is not None and req_id not in active_request_ids:
                continue
            current = set(self._locked_gpu_layers.get(req_id, ()))
            demoted = tuple(sorted(current - set(target)))
            if demoted:
                deposits[req_id] = demoted
        return deposits

    def _physical_placement(self, placement: BatchPlacement) -> BatchPlacement:
        requests = []
        for request in placement.requests:
            tracked = self._requests.get(request.request_id)
            params = (tracked.kv_transfer_params if tracked is not None else None) or {}
            configured = params.get("orbitflow_resident_layers")
            gpu_layers = (
                tuple(int(layer) for layer in configured)
                if configured is not None
                else request.gpu_layers
            )
            prefetch_distance = int(
                params.get(
                    "orbitflow_prefetch_distance",
                    request.prefetch_distance,
                )
            )
            if prefetch_distance < 0:
                raise ValueError("orbitflow_prefetch_distance must be non-negative")
            if len(set(gpu_layers)) != len(gpu_layers) or any(
                layer < 0 or layer >= self._num_layers for layer in gpu_layers
            ):
                raise ValueError(
                    "orbitflow_resident_layers must contain unique valid layer indices"
                )
            offloaded_layers = tuple(
                layer for layer in range(self._num_layers) if layer not in gpu_layers
            )
            for previous, target in zip(
                offloaded_layers, offloaded_layers[1:], strict=False
            ):
                trigger = max(0, target - prefetch_distance)
                if trigger <= previous:
                    raise ValueError(
                        "offloaded layer prefetches overlap in the shared staging "
                        "pool; consecutive offloaded layers must be more than "
                        "orbitflow_prefetch_distance apart "
                        f"(layers={previous},{target}, "
                        f"distance={prefetch_distance})"
                    )
            bytes_per_layer = request.gpu_bytes // max(request.num_gpu_layers, 1)
            requests.append(
                RequestPlacement(
                    request_id=request.request_id,
                    gpu_layers=gpu_layers,
                    predicted_tbt_ms=request.predicted_tbt_ms,
                    gpu_bytes=bytes_per_layer * len(gpu_layers),
                    violates_slo=request.violates_slo,
                    prefetch_distance=prefetch_distance,
                )
            )
        return BatchPlacement(
            epoch=placement.epoch,
            created_at_step=placement.created_at_step,
            expires_at_step=placement.expires_at_step,
            reason=placement.reason,
            requests=tuple(requests),
            paused_request_ids=placement.paused_request_ids,
            admission_deferred_request_ids=(placement.admission_deferred_request_ids),
            solver_backend=placement.solver_backend,
            solver_status=placement.solver_status,
            solver_attempts=placement.solver_attempts,
        )
        logger.info(
            "OrbitFlow admitted late request %s with initial residence %s",
            request.request_id,
            self._initial_gpu_layers,
        )

    def _enforce_physical_capacity(self, placement: BatchPlacement) -> BatchPlacement:
        resident_used = 0
        staging_used = 0
        paused = list(placement.paused_request_ids)
        deferred = list(placement.admission_deferred_request_ids)
        already_paused = set((*paused, *deferred))
        for request in placement.requests:
            tracked = self._requests.get(request.request_id)
            if tracked is None:
                continue
            num_blocks = max(
                1,
                (tracked.num_tokens + self._block_size - 1) // self._block_size,
            )
            resident_need = num_blocks * request.num_gpu_layers
            uses_staging = request.num_gpu_layers < self._num_layers
            staging_need = num_blocks if uses_staging else 0
            impossible = (
                resident_need > self._resident_capacity_blocks
                or staging_need > self._staging_capacity_blocks
            )
            if impossible:
                raise MemoryError(
                    f"request {request.request_id} cannot fit OrbitFlow's "
                    "resident/staging partition; increase GPU memory or "
                    "num_staging_blocks "
                    f"(request_blocks={num_blocks}, "
                    f"resident_layers={request.num_gpu_layers}, "
                    f"resident_need={resident_need}, "
                    f"resident_capacity={self._resident_capacity_blocks}, "
                    f"staging_need={staging_need}, "
                    f"staging_capacity={self._staging_capacity_blocks})"
                )
            fits = (
                resident_used + resident_need <= self._resident_capacity_blocks
                and staging_used + staging_need <= self._staging_capacity_blocks
            )
            if request.request_id in already_paused or not fits:
                if request.request_id not in already_paused:
                    if self._planning_policy == "orbitflow":
                        paused.append(request.request_id)
                    else:
                        deferred.append(request.request_id)
                    already_paused.add(request.request_id)
                continue
            resident_used += resident_need
            staging_used += staging_need
        return BatchPlacement(
            epoch=placement.epoch,
            created_at_step=placement.created_at_step,
            expires_at_step=placement.expires_at_step,
            reason=placement.reason,
            requests=placement.requests,
            paused_request_ids=tuple(paused),
            admission_deferred_request_ids=tuple(deferred),
            solver_backend=placement.solver_backend,
            solver_status=placement.solver_status,
            solver_attempts=placement.solver_attempts,
        )

    def _update_request_block_ids(self, scheduler_output) -> None:
        for request in scheduler_output.scheduled_new_reqs:
            self._request_block_ids[request.req_id] = [
                list(group) for group in request.block_ids
            ]
        cached = scheduler_output.scheduled_cached_reqs
        for req_id, new_groups in zip(cached.req_ids, cached.new_block_ids):
            if new_groups is None:
                continue
            groups = self._request_block_ids.setdefault(
                req_id, [[] for _ in new_groups]
            )
            if req_id in cached.resumed_req_ids:
                groups[:] = [list(group) for group in new_groups]
            else:
                for current, new in zip(groups, new_groups):
                    current.extend(new)
        for req_id in scheduler_output.finished_req_ids:
            self._request_block_ids.pop(req_id, None)
        # V1 preemption frees the request's blocks and resets its computed
        # tokens. Keeping the stale block list would let the pool hand those
        # same blocks to another request while OrbitFlow still attributes them
        # here, which surfaces as a staging alias within a layer.
        for req_id in scheduler_output.preempted_req_ids or ():
            self._request_block_ids.pop(req_id, None)

    def _build_profiles(self, scheduler_output) -> list[RequestProfile]:
        profiles = []
        bytes_per_ms = self._measured_bandwidth_bytes_per_ms or (
            self._transfer_bandwidth * 1_000_000
        )
        layer_ms = self._measured_layer_ms or self._compute_ms
        for req_id in set(scheduler_output.num_scheduled_tokens):
            request = self._requests.get(req_id)
            if request is None:
                continue
            num_blocks = max(
                (len(group) for group in self._request_block_ids.get(req_id, ())),
                default=0,
            )
            kv_bytes_per_layer = num_blocks * self._page_size_bytes
            params = request.kv_transfer_params or {}
            tbt_slo_ms = self._effective_tbt_slo_ms(
                float(
                    params.get(
                        "orbitflow_tbt_slo_ms",
                        self._default_tbt_slo_ms,
                    )
                )
            )
            profiles.append(
                RequestProfile(
                    request_id=req_id,
                    kv_bytes_per_layer=kv_bytes_per_layer,
                    compute_ms=layer_ms * self._num_layers,
                    transfer_ms_per_layer=(kv_bytes_per_layer / bytes_per_ms),
                    tbt_slo_ms=tbt_slo_ms,
                    deposit_ms=self._deposit_ms(req_id, tbt_slo_ms, params),
                    kv_growth_bytes_per_step=(self._page_size_bytes / self._block_size),
                )
            )
        return profiles

    def update_token_deposits(self, token_counts: dict[str, int]) -> None:
        self._token_deposit_counts = dict(token_counts)

    def _effective_tbt_slo_ms(self, requested_slo_ms: float) -> float:
        if getattr(self, "_token_deposit_enabled", False):
            return requested_slo_ms * self._token_deposit_slo_ratio
        return requested_slo_ms

    def _deposit_ms(self, request_id: str, tbt_slo_ms: float, params: dict) -> float:
        count = getattr(self, "_token_deposit_counts", {}).get(request_id)
        if count is not None:
            return count * tbt_slo_ms
        # Preserve the old synthetic override for callers that do not enable
        # the real output-path Token Deposit.
        return float(params.get("orbitflow_deposit_ms", 0.0))

    def on_new_request(self, request) -> None:
        self._requests[request.request_id] = request
        placement = self._prepared_placement
        if placement is None or any(
            item.request_id == request.request_id for item in placement.requests
        ):
            return

        # Requests may arrive while a scheduler step is already admitting the
        # batch, after prepare_requests() has run. The coordinator allocates
        # those requests with its configured initial contiguous residence.
        # Include that exact residence in this step's worker metadata and lock
        # it so the next replan performs a real, deposit-safe migration.
        self._locked_gpu_layers[request.request_id] = self._initial_gpu_layers
        appended = RequestPlacement(
            request_id=request.request_id,
            gpu_layers=self._initial_gpu_layers,
            predicted_tbt_ms=0.0,
            gpu_bytes=0,
            violates_slo=False,
            prefetch_distance=self._fit_prefetch_distance(
                self._initial_gpu_layers, self._default_prefetch_distance
            ),
        )
        self._prepared_placement = BatchPlacement(
            epoch=placement.epoch,
            created_at_step=placement.created_at_step,
            expires_at_step=placement.expires_at_step,
            reason=placement.reason,
            requests=(*placement.requests, appended),
            paused_request_ids=placement.paused_request_ids,
            admission_deferred_request_ids=(placement.admission_deferred_request_ids),
            solver_backend=placement.solver_backend,
            solver_status=placement.solver_status,
            solver_attempts=placement.solver_attempts,
        )

    def request_finished(self, request_id: str) -> None:
        self._requests.pop(request_id, None)
        self._request_block_ids.pop(request_id, None)
        self._locked_gpu_layers.pop(request_id, None)
        self._pending_migrations.pop(request_id, None)
        self._ready_migrations.pop(request_id, None)
        self._applying_migrations.pop(request_id, None)
        self._migration_cooldown.discard(request_id)
        self._pause_depositing_request_ids.discard(request_id)
        self._cpu_paused_request_ids.discard(request_id)
        self._resume_requested_request_ids.discard(request_id)
        self._resume_allocating_request_ids.discard(request_id)
        self._resume_confirming_request_ids.discard(request_id)
        self._completed_resume_request_ids.discard(request_id)
        self._pause_after_migration_request_ids.discard(request_id)
        self._pause_generation.pop(request_id, None)
        self._pause_num_computed_tokens.pop(request_id, None)
