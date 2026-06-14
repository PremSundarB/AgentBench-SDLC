from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.benchmark.models import BenchmarkResult
from src.evaluation.metrics import calculate_metrics


def write_report(
    results: Iterable[BenchmarkResult | dict[str, Any]], output_path: str | Path
) -> tuple[Path, Path]:
    records = [item.to_dict() if isinstance(item, BenchmarkResult) else item for item in results]
    target = Path(output_path)
    json_path = target if target.suffix == ".json" else target.with_suffix(".json")
    csv_path = target.with_suffix(".csv")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metrics": calculate_metrics(records), "results": records}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_csv(records, csv_path)
    return json_path, csv_path


def _write_csv(records: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "task_id", "task_type", "agent", "router", "latency_ms", "retries",
        "passed_tests", "failed_tests", "pass_rate", "exit_code", "failure_category",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in records:
            execution = item.get("execution", {})
            writer.writerow({
                "task_id": item.get("task_id"), "task_type": item.get("task_type"),
                "agent": item.get("agent"), "router": item.get("router"),
                "latency_ms": item.get("latency_ms"), "retries": item.get("retries"),
                "passed_tests": execution.get("passed_tests"),
                "failed_tests": execution.get("failed_tests"),
                "pass_rate": execution.get("pass_rate"), "exit_code": execution.get("exit_code"),
                "failure_category": item.get("failure_category"),
            })

