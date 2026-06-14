from __future__ import annotations

import os
from typing import Any, TypedDict

from src.agents.base_agent import BaseAgent
from src.agents.ollama_client import ChatClient
from src.agents.specialists import AGENT_CLASSES
from src.benchmark.models import AgentResponse, BenchmarkResult, BenchmarkTask, ExecutionResult
from src.evaluation.metrics import failure_category
from src.rl.bandit_router import BanditRouter, calculate_reward
from src.sandbox.docker_runner import DockerRunner

TASK_AGENT_MAP = {
    "code_generation": "code_generation_agent",
    "debugging": "debugging_agent",
    "test_generation": "test_generation_agent",
    "performance_optimization": "optimization_agent",
}


class WorkflowState(TypedDict, total=False):
    task: BenchmarkTask
    agent_name: str
    response: AgentResponse
    execution: ExecutionResult
    retries: int
    feedback: str
    router_name: str
    result: BenchmarkResult


class AgentWorkflow:
    def __init__(
        self,
        *,
        model: str | None = None,
        router: BanditRouter | None = None,
        runner: DockerRunner | None = None,
        client: ChatClient | None = None,
        max_retries: int = 2,
    ) -> None:
        self.router = router
        self.runner = runner or DockerRunner()
        self.max_retries = max_retries
        self.agents: dict[str, BaseAgent] = {
            name: agent_class(model=model, client=client)
            for name, agent_class in AGENT_CLASSES.items()
        }
        self.graph = self._build_graph()

    def run(self, task: BenchmarkTask) -> BenchmarkResult:
        state = self.graph.invoke({"task": task, "retries": 0, "feedback": ""})
        return state["result"]

    def _build_graph(self):
        try:
            from langgraph.graph import END, StateGraph
        except ImportError as exc:
            raise RuntimeError("Install 'langgraph' to run the agent workflow.") from exc

        graph = StateGraph(WorkflowState)
        graph.add_node("route", self._route)
        graph.add_node("generate", self._generate)
        graph.add_node("execute", self._execute)
        graph.add_node("prepare_retry", self._prepare_retry)
        graph.add_node("finalize", self._finalize)
        graph.set_entry_point("route")
        graph.add_edge("route", "generate")
        graph.add_edge("generate", "execute")
        graph.add_conditional_edges(
            "execute", self._next_step, {"retry": "prepare_retry", "finish": "finalize"}
        )
        graph.add_edge("prepare_retry", "generate")
        graph.add_edge("finalize", END)
        return graph.compile()

    def _route(self, state: WorkflowState) -> dict[str, Any]:
        task = state["task"]
        if self.router:
            return {
                "agent_name": self.router.select_arm(task.task_type.value),
                "router_name": self.router.strategy,
            }
        return {
            "agent_name": TASK_AGENT_MAP[task.task_type.value],
            "router_name": "specialist",
        }

    def _generate(self, state: WorkflowState) -> dict[str, Any]:
        response = self.agents[state["agent_name"]].solve(
            state["task"], feedback=state.get("feedback") or None
        )
        previous = state.get("response")
        if previous:
            response.latency_ms += previous.latency_ms
            response.tool_calls = previous.tool_calls + response.tool_calls
        return {"response": response}

    def _execute(self, state: WorkflowState) -> dict[str, Any]:
        task = state["task"]
        execution = self.runner.run(
            state["response"].generated_code,
            task.visible_tests,
            task.hidden_tests,
            timeout_seconds=task.timeout_seconds,
        )
        return {"execution": execution}

    def _next_step(self, state: WorkflowState) -> str:
        can_retry = state.get("retries", 0) < self.max_retries
        return "retry" if can_retry and not state["execution"].all_passed else "finish"

    def _prepare_retry(self, state: WorkflowState) -> dict[str, Any]:
        execution = state["execution"]
        previous_code = state["response"].generated_code
        feedback = (
            "The submitted solution failed pytest. Diagnose the root cause from this output, "
            "preserve any already-correct behavior, and return a complete corrected file.\n\n"
            f"Previous submitted solution:\n{previous_code}\n\n"
            + _sanitize_feedback(execution.stdout, execution.stderr)
        )
        return {"retries": state.get("retries", 0) + 1, "feedback": feedback}

    def _finalize(self, state: WorkflowState) -> dict[str, Any]:
        task = state["task"]
        response = state["response"]
        execution = state["execution"]
        retries = state.get("retries", 0)
        category = failure_category(execution)
        result = BenchmarkResult(
            task_id=task.task_id,
            task_type=task.task_type.value,
            agent=state["agent_name"],
            router=state["router_name"],
            generated_code=response.generated_code,
            explanation=response.explanation,
            tool_calls=response.tool_calls,
            latency_ms=response.latency_ms + execution.runtime_ms,
            retries=retries,
            execution=execution,
            failure_category=category,
        )
        if self.router:
            latency_threshold = float(os.getenv("AGENTBENCH_LATENCY_THRESHOLD_MS", "10000"))
            reward = calculate_reward(
                pass_rate=execution.pass_rate,
                all_tests_passed=execution.all_passed,
                latency_ms=result.latency_ms,
                latency_threshold_ms=latency_threshold,
                retries=retries,
                execution_failed=execution.exit_code not in {0, 1},
            )
            self.router.record(
                task_id=task.task_id,
                task_type=task.task_type.value,
                arm=state["agent_name"],
                reward=reward,
                pass_rate=execution.pass_rate,
                latency_ms=result.latency_ms,
                retries=retries,
                execution_failed=execution.exit_code not in {0, 1},
            )
        return {"result": result}


def _sanitize_feedback(stdout: str, stderr: str, limit: int = 4000) -> str:
    feedback = f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    return feedback[-limit:]
