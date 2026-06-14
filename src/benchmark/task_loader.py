from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from src.benchmark.models import BenchmarkTask

SCHEMA_PATH = Path(__file__).with_name("task_schema.json")


def load_schema() -> dict[str, object]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def load_task(path: str | Path, *, validate: bool = True) -> BenchmarkTask:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if validate:
        Draft202012Validator(load_schema()).validate(value)
    return BenchmarkTask.from_dict(value)


def load_tasks(path: str | Path, *, validate: bool = True) -> list[BenchmarkTask]:
    root = Path(path)
    paths = [root] if root.is_file() else sorted(root.rglob("*.json"))
    return [load_task(task_path, validate=validate) for task_path in paths]

