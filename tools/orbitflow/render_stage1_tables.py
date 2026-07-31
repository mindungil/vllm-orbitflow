# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Render every declared Stage 1 result family as auditable Markdown tables."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tools.orbitflow.audit_stage1_results import (  # noqa: E402
    audit_companion_artifacts,
    audit_result,
)
from tools.orbitflow.run_stage1_campaign import (  # noqa: E402
    REPO_ROOT,
    expand_runs,
)
from tools.orbitflow.summarize_stage1_results import (  # noqa: E402
    summarize_metrics,
    summarize_planner_trace,
)

DEFAULT_SPECS = (
    REPO_ROOT / "benchmarks/orbitflow/stage1_campaign.json",
    REPO_ROOT / "benchmarks/orbitflow/stage1_70b_campaign.json",
)
REPORT_METRICS = (
    ("output_token_throughput", "Output tok/s"),
    ("p99_itl_ms", "p99 ITL ms"),
    ("request_tbt_slo_attainment", "TBT attainment"),
    ("request_tpot_slo_attainment", "TPOT attainment"),
    ("median_ttft_ms", "Median TTFT ms"),
    ("median_e2e_ms", "Median E2E ms"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", action="append", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def group_key(run: dict[str, Any]) -> str:
    identity = {
        "suite": run["suite"],
        "name": run["name"],
        "dimensions": {
            key: value for key, value in run["dimensions"].items() if key != "seed"
        },
    }
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def slim_result(result: dict[str, Any]) -> dict[str, Any]:
    keys = {
        "elapsed_s",
        "output_token_throughput",
        "mean_itl_ms",
        "p95_itl_ms",
        "p99_itl_ms",
        "max_itl_ms",
        "token_interval_slo_attainment",
        "request_tbt_slo_attainment",
        "request_tpot_slo_attainment",
        "ttft_ms",
        "e2e_ms",
    }
    return {key: result[key] for key in keys if key in result}


def format_number(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:.1f}"
    if magnitude >= 1:
        return f"{value:.3f}"
    return f"{value:.4f}"


def format_metric(metrics: dict[str, Any], name: str) -> str:
    metric = metrics.get(name)
    if metric is None:
        return "—"
    low, high = metric["median_bootstrap_95ci"]
    return (
        f"{format_number(metric['median'])} "
        f"[{format_number(low)}, {format_number(high)}]"
    )


def format_planner_pair(planner: dict[str, Any], median_key: str, p95_key: str) -> str:
    median = planner[median_key]
    p95 = planner[p95_key]
    if median is None or p95 is None:
        return "—"
    return f"{format_number(median)}/{format_number(p95)}"


def planner_summary(planner_paths: list[Path]) -> dict[str, Any]:
    summaries = [
        summarize_planner_trace(path) for path in planner_paths if path.exists()
    ]

    def median_of(field: str, statistic: str) -> float | None:
        values = [
            float(summary[field][statistic])
            for summary in summaries
            if summary.get(field) is not None
        ]
        return statistics.median(values) if values else None

    backend_outcomes: defaultdict[str, int] = defaultdict(int)
    attempt_outcomes: defaultdict[str, int] = defaultdict(int)
    for summary in summaries:
        for key, value in summary.get("solver_backend_outcomes", {}).items():
            backend_outcomes[key] += int(value)
        for key, value in summary.get("solver_attempt_outcomes", {}).items():
            attempt_outcomes[key] += int(value)

    return {
        "solve_median_ms": median_of("solve_ms", "median"),
        "solve_p95_ms": median_of("solve_ms", "p95"),
        "submit_to_terminal_median_ms": median_of("submit_to_terminal_ms", "median"),
        "submit_to_terminal_p95_ms": median_of("submit_to_terminal_ms", "p95"),
        "stale": sum(
            int(summary["event_counts"].get("stale", 0)) for summary in summaries
        ),
        "errors": sum(
            int(summary["event_counts"].get("error", 0)) for summary in summaries
        ),
        "backend_outcomes": dict(sorted(backend_outcomes.items())),
        "attempt_outcomes": dict(sorted(attempt_outcomes.items())),
    }


def render_report(
    groups: dict[str, list[dict[str, Any]]],
    missing: list[str],
    invalid: list[dict[str, Any]],
    bootstrap_samples: int,
) -> str:
    lines = [
        "# OrbitFlow vLLM V1 Stage 1 재현 표",
        "",
        "이 문서는 선언된 campaign과 원시 결과에서 자동 생성된다.",
        "",
        f"- 선언 treatment group: {len(groups)}",
        f"- 누락 run: {len(missing)}",
        f"- 무효 run: {len(invalid)}",
        "",
    ]
    by_suite: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]]]]] = (
        defaultdict(list)
    )
    for key, repetitions in groups.items():
        identity = json.loads(key)
        by_suite[identity["suite"]].append((identity, repetitions))

    for suite, entries in sorted(by_suite.items()):
        scope_note = (
            "Paper scope: 동일 모델 계열·workload 의미의 상대 비교이며 "
            "원 논문의 Ampere 절대 수치 재현이 아니다. V1 scope: prefix "
            "caching, speculative decoding, pipeline parallelism, async "
            "scheduling은 비활성화된 조건이다."
        )
        lines.extend(
            [
                f"## {suite}",
                "",
                scope_note,
                "",
                "| Treatment | Dimensions | n | "
                + " | ".join(label for _, label in REPORT_METRICS)
                + " | Planner solve median/p95 ms | Planner E2E median/p95 ms "
                "| Backend outcomes | Attempt outcomes | Stale | Errors |",
                "| --- | ---: | ---: | "
                + " | ".join(["---:"] * len(REPORT_METRICS))
                + " | ---: | ---: | --- | --- | ---: | ---: |",
            ]
        )
        for identity, repetitions in sorted(
            entries,
            key=lambda item: json.dumps(item[0], sort_keys=True),
        ):
            metrics = summarize_metrics(
                [item["result"] for item in repetitions], bootstrap_samples
            )
            planner = planner_summary([item["planner_path"] for item in repetitions])
            dimensions = json.dumps(
                identity["dimensions"], sort_keys=True, separators=(",", ":")
            )
            metric_cells = [format_metric(metrics, name) for name, _ in REPORT_METRICS]
            solve = format_planner_pair(planner, "solve_median_ms", "solve_p95_ms")
            end_to_end = format_planner_pair(
                planner,
                "submit_to_terminal_median_ms",
                "submit_to_terminal_p95_ms",
            )
            cells = [
                identity["name"],
                dimensions,
                str(len(repetitions)),
                *metric_cells,
                solve,
                end_to_end,
                json.dumps(planner["backend_outcomes"], sort_keys=True),
                json.dumps(planner["attempt_outcomes"], sort_keys=True),
                str(planner["stale"]),
                str(planner["errors"]),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    if missing or invalid:
        lines.extend(["## Incomplete evidence", ""])
        lines.extend(f"- missing: `{run_id}`" for run_id in missing)
        lines.extend(
            f"- invalid: `{item['run_id']}` — {'; '.join(item['errors'])}"
            for item in invalid
        )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    specs = args.spec or list(DEFAULT_SPECS)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing: list[str] = []
    invalid: list[dict[str, Any]] = []
    seen_outputs: set[str] = set()
    for spec_path in specs:
        spec = json.loads(spec_path.read_text())
        for run in expand_runs(spec, None):
            output = Path(run["output"])
            key = group_key(run)
            groups.setdefault(key, [])
            if str(output) in seen_outputs:
                raise ValueError(f"duplicate declared output: {output}")
            seen_outputs.add(str(output))
            if not output.exists():
                missing.append(run["run_id"])
                continue
            try:
                result = json.loads(output.read_text())
            except (json.JSONDecodeError, OSError) as error:
                invalid.append({"run_id": run["run_id"], "errors": [str(error)]})
                continue
            errors = audit_result(run, result)
            errors.extend(audit_companion_artifacts(run))
            if errors:
                invalid.append({"run_id": run["run_id"], "errors": errors})
                continue
            groups[key].append(
                {
                    "result": slim_result(result),
                    "planner_path": Path(run["planner_trace"]),
                }
            )

    rendered = render_report(groups, missing, invalid, args.bootstrap_samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n")
    print(rendered)
    if (missing or invalid) and not args.allow_incomplete:
        sys.exit(1)


if __name__ == "__main__":
    main()
