from src.benchmark.models import BenchmarkResult, ExecutionResult
from src.evaluation.metrics import calculate_metrics, failure_category


def test_metrics() -> None:
    execution = ExecutionResult("1 passed", "", 1, 0, 4, 0)
    result = BenchmarkResult(
        "task", "debugging", "agent", "specialist", "code", "", [], 10, 0, execution
    )
    metrics = calculate_metrics([result])
    assert metrics["pass_at_1"] == 1.0
    assert metrics["task_accuracy"] == 1.0
    assert failure_category(execution) == "none"

