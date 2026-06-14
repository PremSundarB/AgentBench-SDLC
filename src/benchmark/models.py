from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class TaskType(StrEnum):
    CODE_GENERATION = "code_generation"
    DEBUGGING = "debugging"
    TEST_GENERATION = "test_generation"
    PERFORMANCE_OPTIMIZATION = "performance_optimization"


@dataclass(slots=True)
class BenchmarkTask:
    task_id: str
    task_type: TaskType
    difficulty: str
    prompt: str
    starter_code: str
    hidden_tests: str
    visible_tests: str
    expected_behavior: str
    timeout_seconds: int = 10

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> BenchmarkTask:
        return cls(
            task_id=value["task_id"],
            task_type=TaskType(value["task_type"]),
            difficulty=value["difficulty"],
            prompt=value["prompt"],
            starter_code=value.get("starter_code", ""),
            hidden_tests=value.get("hidden_tests", ""),
            visible_tests=value.get("visible_tests", ""),
            expected_behavior=value["expected_behavior"],
            timeout_seconds=int(value.get("timeout_seconds", 10)),
        )

    def to_dict(self, *, include_hidden_tests: bool = True) -> dict[str, Any]:
        result = asdict(self)
        result["task_type"] = self.task_type.value
        if not include_hidden_tests:
            result.pop("hidden_tests")
        return result


@dataclass(slots=True)
class AgentResponse:
    generated_code: str
    explanation: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ExecutionResult:
    stdout: str
    stderr: str
    passed_tests: int
    failed_tests: int
    runtime_ms: float
    exit_code: int
    timed_out: bool = False

    @property
    def total_tests(self) -> int:
        return self.passed_tests + self.failed_tests

    @property
    def pass_rate(self) -> float:
        return self.passed_tests / self.total_tests if self.total_tests else 0.0

    @property
    def all_passed(self) -> bool:
        return self.exit_code == 0 and self.failed_tests == 0 and self.passed_tests > 0

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            total_tests=self.total_tests,
            pass_rate=self.pass_rate,
            all_passed=self.all_passed,
        )
        return result


@dataclass(slots=True)
class BenchmarkResult:
    task_id: str
    task_type: str
    agent: str
    router: str
    generated_code: str
    explanation: str
    tool_calls: list[dict[str, Any]]
    latency_ms: float
    retries: int
    execution: ExecutionResult
    failure_category: str = "none"

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["execution"] = self.execution.to_dict()
        return result

