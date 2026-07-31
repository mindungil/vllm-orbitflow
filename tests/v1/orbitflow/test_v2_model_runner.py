# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from vllm.v1.core.sched.output import CachedRequestData
from vllm.v1.worker.gpu.model_runner import GPUModelRunner


def test_resumed_request_overwrites_v2_block_table() -> None:
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.req_states = SimpleNamespace(
        num_computed_tokens_np=np.array([0, 0], dtype=np.int32),
        req_id_to_index={"resumed": 0, "running": 1},
        prefill_len=SimpleNamespace(np=np.array([16, 16], dtype=np.int32)),
        num_computed_prefill_tokens=np.zeros(2, dtype=np.int32),
    )
    runner.block_tables = Mock()
    scheduler_output = SimpleNamespace(
        scheduled_cached_reqs=CachedRequestData(
            req_ids=["resumed", "running"],
            resumed_req_ids={"resumed"},
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[([10, 11],), ([20],)],
            num_computed_tokens=[16, 16],
            num_output_tokens=[0, 0],
        ),
        new_block_ids_to_zero=None,
        kv_cache_block_copies=None,
    )

    runner.update_requests(scheduler_output)

    assert runner.block_tables.append_block_ids.call_args_list == [
        ((0, ([10, 11],)), {"overwrite": True}),
        ((1, ([20],)), {"overwrite": False}),
    ]
