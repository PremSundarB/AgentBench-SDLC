from src.agents.base_agent import BaseAgent, _parse_response, validate_generated_code
from src.benchmark.models import BenchmarkTask, TaskType


class FakeClient:
    def chat(self, **_kwargs):
        content = '{"generated_code":"x = 1","explanation":"ok","tool_calls":[]}'
        return {"message": {"content": content}}


def test_agent_parses_structured_response() -> None:
    task = BenchmarkTask(
        "test", TaskType.CODE_GENERATION, "easy", "Write a small implementation.", "",
        "", "", "It works.", 5,
    )
    response = BaseAgent(client=FakeClient()).solve(task)
    assert response.generated_code == "x = 1\n"
    assert response.explanation == "ok"
    assert response.latency_ms >= 0


def test_validation_rejects_unchanged_placeholder() -> None:
    task = BenchmarkTask(
        "test", TaskType.CODE_GENERATION, "easy", "Write a small implementation.",
        "def solve():\n    pass\n", "", "", "It works.", 5,
    )
    assert "pass" in validate_generated_code(task.starter_code, task)


def test_validation_accepts_complete_required_api() -> None:
    task = BenchmarkTask(
        "test", TaskType.CODE_GENERATION, "easy", "Write a small implementation.",
        "def solve():\n    pass\n", "", "", "It works.", 5,
    )
    assert validate_generated_code("def solve():\n    return 1\n", task) == ""


def test_parse_response_accepts_typed_ollama_message() -> None:
    class Message:
        content = '{"generated_code": "x = 1"}'

    class Response:
        message = Message()

    assert _parse_response(Response())["generated_code"] == "x = 1"
