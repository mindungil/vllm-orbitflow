# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.orbitflow.token_deposit import OrbitFlowTokenDeposit


def output(
    request_id: str,
    tokens: list[int],
    finish_reason: FinishReason | None = None,
) -> EngineCoreOutput:
    return EngineCoreOutput(
        request_id=request_id,
        new_token_ids=tokens,
        finish_reason=finish_reason,
    )


def test_token_deposit_paces_and_reports_real_backlog() -> None:
    deposit = OrbitFlowTokenDeposit()
    deposit.register("r", 100.0)

    produced = {0: EngineCoreOutputs(outputs=[output("r", [1]), output("r", [2])])}
    assert not deposit.process(produced, 10.0)[0].outputs
    assert deposit.token_counts() == {"r": 2}
    assert not deposit.poll(10.099)

    released = deposit.poll(10.1)
    assert [item.new_token_ids for item in released[0].outputs] == [[1]]
    assert deposit.token_counts() == {"r": 1}

    released = deposit.poll(10.2)
    assert [item.new_token_ids for item in released[0].outputs] == [[2]]
    assert deposit.token_counts() == {"r": 0}
    assert not deposit.has_pending()


def test_token_deposit_flushes_remaining_tokens_when_generation_finishes() -> None:
    deposit = OrbitFlowTokenDeposit()
    deposit.register("r", 50.0)
    final = output("r", [3], FinishReason.LENGTH)
    produced = {2: EngineCoreOutputs(outputs=[final], finished_requests={"r"})}

    flushed = deposit.process(produced, 1.0)
    assert flushed[2].outputs == [final]
    assert flushed[2].finished_requests == {"r"}
    assert not deposit.has_pending()


def test_token_deposit_final_burst_preserves_fifo_and_client_routing() -> None:
    deposit = OrbitFlowTokenDeposit()
    deposit.register("r", 100.0)
    first = output("r", [1, 2])
    final = output("r", [3], FinishReason.LENGTH)

    held = deposit.process({0: EngineCoreOutputs(outputs=[first])}, 1.0)
    assert not held[0].outputs

    flushed = deposit.process(
        {1: EngineCoreOutputs(outputs=[final], finished_requests={"r"})},
        1.01,
    )
    assert flushed[0].outputs == [first]
    assert flushed[1].outputs == [final]
    assert flushed[1].finished_requests == {"r"}
    assert deposit.token_counts() == {}


def test_token_deposit_finished_output_alone_flushes_and_unregisters() -> None:
    deposit = OrbitFlowTokenDeposit()
    deposit.register("r", 100.0)
    deposit.process({0: EngineCoreOutputs(outputs=[output("r", [1])])}, 1.0)

    final = output("r", [2, 3], FinishReason.LENGTH)
    flushed = deposit.process({0: EngineCoreOutputs(outputs=[final])}, 1.01)

    assert [item.new_token_ids for item in flushed[0].outputs] == [[1], [2, 3]]
    assert deposit.token_counts() == {}
    assert not deposit.poll(2.0)


def test_token_deposit_finishing_one_request_does_not_flush_another() -> None:
    deposit = OrbitFlowTokenDeposit()
    deposit.register("a", 100.0)
    deposit.register("b", 100.0)
    deposit.process(
        {0: EngineCoreOutputs(outputs=[output("a", [1]), output("b", [8, 9])])},
        1.0,
    )

    final = output("a", [2], FinishReason.LENGTH)
    flushed = deposit.process(
        {0: EngineCoreOutputs(outputs=[final], finished_requests={"a"})},
        1.01,
    )

    assert [item.new_token_ids for item in flushed[0].outputs] == [[1], [2]]
    assert flushed[0].finished_requests == {"a"}
    assert deposit.token_counts() == {"b": 2}
    assert deposit.has_pending()


def test_token_deposit_preserves_speculative_chunks() -> None:
    deposit = OrbitFlowTokenDeposit()
    deposit.register("r", 10.0)
    chunk = output("r", [1, 2, 3])
    deposit.process({0: EngineCoreOutputs(outputs=[chunk])}, 5.0)

    assert not deposit.poll(5.029)
    assert deposit.poll(5.03)[0].outputs == [chunk]


def test_token_deposit_abort_discards_pending_output() -> None:
    deposit = OrbitFlowTokenDeposit()
    deposit.register("r", 100.0)
    deposit.process({0: EngineCoreOutputs(outputs=[output("r", [1])])}, 0.0)

    deposit.abort(["r"])

    assert not deposit.has_pending()
    assert not deposit.poll(1.0)
    assert deposit.token_counts() == {}


def test_empty_deposit_does_not_bank_emission_credit() -> None:
    deposit = OrbitFlowTokenDeposit()
    deposit.register("r", 100.0)
    deposit.process({}, 1.0)

    produced = {0: EngineCoreOutputs(outputs=[output("r", [1])])}
    assert not deposit.process(produced, 10.0)[0].outputs
    assert not deposit.poll(10.099)
    assert deposit.poll(10.1)[0].outputs[0].new_token_ids == [1]


def test_token_deposit_applies_slo_ratio() -> None:
    deposit = OrbitFlowTokenDeposit(slo_ratio=2.5)
    deposit.register("r", 40.0)
    produced = {0: EngineCoreOutputs(outputs=[output("r", [1])])}

    deposit.process(produced, 2.0)

    assert not deposit.poll(2.099)
    assert deposit.poll(2.1)[0].outputs[0].new_token_ids == [1]


def test_finished_set_without_tokens_unregisters_request() -> None:
    deposit = OrbitFlowTokenDeposit()
    deposit.register("r", 100.0)

    outputs = deposit.process({0: EngineCoreOutputs(finished_requests={"r"})}, 1.0)

    assert outputs[0].finished_requests == {"r"}
    assert deposit.token_counts() == {}
