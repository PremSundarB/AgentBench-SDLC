from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from statistics import mean
from typing import Any

from src.benchmark.models import BenchmarkResult, ExecutionResult


def failure_category(execution: ExecutionResult) -> str:
    combined = f"{execution.stdout}\n{execution.stderr}".lower()
    if execution.all_passed:
        return "none"
    if execution.timed_out:
        return "timeout"
    if execution.exit_code in {125, 126, 127} or "docker" in combined:
        return "sandbox_error"
    if "syntaxerror" in combined or "indentationerror" in combined:
        return "syntax_error"
    if "collection error" in combined or "error collecting" in combined:
        return "test_collection_error"
    if execution.failed_tests:
        return "test_failure"
    return "execution_error"


def calculate_metrics(results: Iterable[BenchmarkResult | dict[str, Any]]) -> dict[str, Any]:
    records = [_flatten(result) for result in results]
    if not records:
        return _empty_metrics()
    latencies = sorted(float(item["latency_ms"]) for item in records)
    categories = Counter(str(item["failure_category"]) for item in records)
    return {
        "pass_at_1": mean(
            1.0 if item["all_passed"] and item["retries"] == 0 else 0.0
            for item in records
        ),
        "task_accuracy": mean(1.0 if item["all_passed"] else 0.0 for item in records),
        "test_pass_rate": mean(float(item["pass_rate"]) for item in records),
        "average_latency_ms": mean(latencies),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "retry_rate": mean(1.0 if item["retries"] > 0 else 0.0 for item in records),
        "tool_call_count": sum(int(item["tool_call_count"]) for item in records),
        "failure_categories": dict(sorted(categories.items())),
        "total_tasks": len(records),
    }


def _flatten(result: BenchmarkResult | dict[str, Any]) -> dict[str, Any]:
    if isinstance(result, BenchmarkResult):
        return {
            "all_passed": result.execution.all_passed,
            "pass_rate": result.execution.pass_rate,
            "latency_ms": result.latency_ms,
            "retries": result.retries,
            "tool_call_count": len(result.tool_calls),
            "failure_category": result.failure_category,
        }
    execution = result.get("execution", {})
    return {
        "all_passed": execution.get("all_passed", False),
        "pass_rate": execution.get("pass_rate", 0.0),
        "latency_ms": result.get("latency_ms", 0.0),
        "retries": result.get("retries", 0),
        "tool_call_count": len(result.get("tool_calls", [])),
        "failure_category": result.get("failure_category", "unknown"),
    }


def _percentile(sorted_values: list[float], quantile: float) -> float:
    index = max(0, math.ceil(quantile * len(sorted_values)) - 1)
    return sorted_values[index]


def _empty_metrics() -> dict[str, Any]:
    return {
        "pass_at_1": 0.0, "task_accuracy": 0.0, "test_pass_rate": 0.0,
        "average_latency_ms": 0.0, "p95_latency_ms": 0.0, "retry_rate": 0.0,
        "tool_call_count": 0, "failure_categories": {}, "total_tasks": 0,
    }
