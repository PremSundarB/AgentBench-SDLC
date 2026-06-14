from pathlib import Path

from src.benchmark.task_loader import load_tasks


def test_all_sample_tasks_validate() -> None:
    tasks = load_tasks(Path(__file__).parents[1] / "tasks")
    assert len(tasks) == 20
    assert len({task.task_id for task in tasks}) == 20
    assert {task.task_type.value for task in tasks} == {
        "code_generation", "debugging", "test_generation", "performance_optimization"
    }

