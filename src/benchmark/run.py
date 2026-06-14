from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.agents.langgraph_workflow import AgentWorkflow
from src.benchmark.task_loader import load_tasks
from src.evaluation.report import write_report
from src.rl.bandit_router import BanditRouter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the AgentBench-SDLC benchmark")
    parser.add_argument("--tasks", default="tasks/", help="Task JSON file or directory")
    parser.add_argument("--router", choices=["specialist", "rl"], default="rl")
    parser.add_argument("--strategy", choices=["ucb", "epsilon_greedy"], default="ucb")
    parser.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b"))
    parser.add_argument("--output", default="results/run.json")
    parser.add_argument(
        "--db", default=os.getenv("AGENTBENCH_ROUTER_DB", "data/routing_history.db")
    )
    parser.add_argument("--limit", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tasks = load_tasks(args.tasks)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    router = BanditRouter(args.db, strategy=args.strategy) if args.router == "rl" else None
    workflow = AgentWorkflow(model=args.model, router=router)
    results = []
    for index, task in enumerate(tasks, start=1):
        print(f"[{index}/{len(tasks)}] {task.task_id}", flush=True)
        results.append(workflow.run(task))
    json_path, csv_path = write_report(results, Path(args.output))
    print(f"Wrote {json_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
