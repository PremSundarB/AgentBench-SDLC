from __future__ import annotations

import ast
import json
import os
import re
import time
from collections.abc import Mapping
from typing import Any

from src.agents.ollama_client import ChatClient, OllamaClient
from src.benchmark.models import AgentResponse, BenchmarkTask

BASE_SYSTEM_PROMPT = """You are a senior Python engineer solving an isolated benchmark task.
Return strict JSON with keys generated_code, explanation, and tool_calls.
generated_code must be a complete solution.py file with no Markdown fences.
Do not reveal or discuss hidden tests. Use only the Python standard library unless asked otherwise.
tool_calls is a JSON list describing any reasoning tools used; use [] when none were used.
Implement every required function and class. Never return placeholders, pass-only bodies,
TODOs, test code, Markdown, or commentary inside generated_code.
Treat Expected behavior as a mandatory checklist. Match specified exception types exactly and
handle boundary cases such as empty input, zero capacity, duplicates, and unhashable values."""


class BaseAgent:
    name = "base_agent"
    system_prompt = BASE_SYSTEM_PROMPT

    def __init__(self, model: str | None = None, client: ChatClient | None = None) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
        self._client = client

    @property
    def client(self) -> ChatClient:
        if self._client is None:
            self._client = OllamaClient()
        return self._client

    def solve(self, task: BenchmarkTask, feedback: str | None = None) -> AgentResponse:
        started = time.perf_counter()
        correction = feedback
        payload: dict[str, Any] = {}
        code = task.starter_code
        validation_error = "No model response was generated."
        for _attempt in range(3):
            response = self.client.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": self._task_prompt(task, correction)},
                ],
                format="json",
                options={
                    "temperature": 0.3 if correction else 0.0,
                    "num_ctx": 8192,
                    "num_predict": 1024,
                },
            )
            payload = _parse_response(response)
            code = _clean_code(str(payload.get("generated_code", "")))
            validation_error = validate_generated_code(code, task)
            if not validation_error:
                break
            correction = (
                f"Your previous answer was rejected before testing: {validation_error}\n"
                "Return a corrected complete solution. Do not return the starter code unchanged."
            )
        latency_ms = (time.perf_counter() - started) * 1000
        return AgentResponse(
            generated_code=code or task.starter_code,
            explanation=str(payload.get("explanation", validation_error)),
            tool_calls=_normalize_tool_calls(payload.get("tool_calls", [])),
            latency_ms=latency_ms,
        )

    def _task_prompt(self, task: BenchmarkTask, feedback: str | None) -> str:
        sections = [
            f"Task ID: {task.task_id}",
            f"Task type: {task.task_type.value}",
            f"Difficulty: {task.difficulty}",
            f"Prompt:\n{task.prompt}",
            f"Starter code:\n{task.starter_code}",
            f"Visible tests:\n{task.visible_tests}",
            f"Expected behavior:\n{task.expected_behavior}",
        ]
        if feedback:
            sections.append(
                "Repair instructions:\n"
                f"{feedback}\n\nReturn the entire corrected solution.py, not a patch."
            )
        return "\n\n".join(sections)


def _parse_response(response: Any) -> dict[str, Any]:
    message = response.get("message", {}) if isinstance(response, Mapping) else response.message
    if isinstance(message, Mapping):
        content = message.get("content", "{}")
    else:
        content = getattr(message, "content", "{}")
    if isinstance(content, Mapping):
        return content
    try:
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        code_match = re.search(r"```(?:python)?\s*(.*?)```", str(content), re.DOTALL)
        return {
            "generated_code": code_match.group(1) if code_match else str(content),
            "explanation": "Recovered code from an unstructured model response.",
        }


def _clean_code(code: str) -> str:
    code = code.strip()
    fenced = re.fullmatch(r"```(?:python)?\s*(.*?)```", code, re.DOTALL)
    if fenced:
        code = fenced.group(1).strip()
    return code + "\n" if code else ""


def validate_generated_code(code: str, task: BenchmarkTask) -> str:
    if not code.strip():
        return "generated_code was empty"
    try:
        generated_tree = ast.parse(code)
    except SyntaxError as exc:
        return f"generated_code is invalid Python: {exc.msg} at line {exc.lineno}"

    required_names = _public_definitions(task.starter_code)
    generated_names = _public_definitions(code)
    missing = sorted(required_names - generated_names)
    if missing:
        return f"required definitions are missing: {', '.join(missing)}"
    if _has_placeholder_body(generated_tree):
        return (
            "one or more required definitions still contain pass, ellipsis, "
            "or NotImplementedError"
        )
    if code.strip() == task.starter_code.strip() and _contains_placeholder(task.starter_code):
        return "the starter code was returned unchanged"
    return ""


def _public_definitions(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and not node.name.startswith("_")
    }


def _contains_placeholder(code: str) -> bool:
    try:
        return _has_placeholder_body(ast.parse(code))
    except SyntaxError:
        return True


def _has_placeholder_body(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        statements = node.body
        if len(statements) != 1:
            continue
        statement = statements[0]
        if isinstance(statement, ast.Pass):
            return True
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            if statement.value.value is Ellipsis:
                return True
        if isinstance(statement, ast.Raise) and isinstance(statement.exc, ast.Call):
            is_not_implemented = (
                isinstance(statement.exc.func, ast.Name)
                and statement.exc.func.id == "NotImplementedError"
            )
            if is_not_implemented:
                return True
    return False


def _normalize_tool_calls(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item if isinstance(item, dict) else {"name": str(item)} for item in value]
