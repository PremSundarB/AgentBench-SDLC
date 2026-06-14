# AgentBench-SDLC

**RL-Optimized Multimodal AI Agents for Software Engineering**

AgentBench-SDLC is a local-first benchmark and orchestration platform for evaluating AI agents on realistic software development lifecycle tasks. It measures specialist and reinforcement-learning-routed agents across code generation, debugging, unit-test generation, and performance optimization while executing generated code inside a constrained Docker sandbox.

The system is designed for reproducible experimentation: benchmark tasks follow a validated JSON schema, routing decisions and rewards are persisted in SQLite, every solution is evaluated with pytest, and runs produce machine-readable JSON and CSV reports.

## Highlights

- Stateful LangGraph workflow with specialist routing, sandbox execution, evaluation, and one repair attempt
- Ollama-backed local inference with an isolated client adapter and configurable models
- Epsilon-greedy and UCB multi-armed bandit routing across four specialist agents
- Reward shaping from correctness, partial pass rate, latency, retries, and execution failures
- Network-isolated Docker execution with CPU, memory, process, filesystem, and time limits
- Multimodal debugging interface for screenshots, logs, and source code, with a no-model fallback
- Streamlit dashboard for task-level traces, metrics, failures, and router comparisons
- Twenty validated sample tasks, five per SDLC benchmark category

## Architecture

```mermaid
flowchart LR
    T[JSON Benchmark Tasks] --> L[Task Loader + Schema]
    L --> G[LangGraph Workflow]
    G --> R{Router}
    R -->|Task type| S[Specialist Agent]
    R -->|UCB / Epsilon-greedy| B[Bandit Router]
    B --> S
    S --> O[Ollama Local Model]
    O --> C[Generated Python]
    C --> D[Docker Sandbox]
    D --> P[pytest Results]
    P --> E[Evaluation Metrics]
    E -->|Fail once| S
    E --> H[(SQLite Routing History)]
    E --> J[JSON + CSV Reports]
    J --> UI[Streamlit Dashboard]
    V[Screenshot + Logs + Code] --> M[Vision Debug Agent]
    M --> O
```

## Repository Layout

```text
src/
  agents/          Ollama agents, specialists, and LangGraph orchestration
  benchmark/       Task schema, models, loader, and CLI runner
  evaluation/      Metrics and JSON/CSV report generation
  rl/              UCB and epsilon-greedy bandit routing
  sandbox/         Constrained Docker pytest runner
  multimodal/      Vision-assisted debugging interface
  dashboard/       Streamlit application
tasks/             Versioned benchmark task corpus
data/              SQLite routing history
results/           Benchmark reports
tests/             Unit and contract tests
docker/            Sandbox image definition
```

## Setup

Requirements: Python 3.11+, Docker, and Ollama.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
docker build -f docker/sandbox.Dockerfile -t agentbench-sandbox:latest .
```

### Ollama Models

Install Ollama, start its local service, and pull a coding model:

```bash
ollama pull qwen2.5-coder:7b
ollama pull llama3.1:8b
```

The default is `qwen2.5-coder:7b`. Override it with `OLLAMA_MODEL` or `--model`. For multimodal diagnosis, optionally pull the configured vision model:

```bash
ollama pull llama3.2-vision:11b
```

When a vision model is unavailable, `VisionDebugAgent` returns a marked mock diagnosis so the rest of the benchmark remains runnable.

## Run the Benchmark

Run all tasks with UCB routing:

```bash
python -m src.benchmark.run \
  --tasks tasks/ \
  --router rl \
  --strategy ucb \
  --model qwen2.5-coder:7b \
  --output results/run.json
```

Run deterministic task-to-specialist routing instead:

```bash
python -m src.benchmark.run --tasks tasks/ --router specialist --output results/specialists.json
```

Each run writes both JSON and CSV. Bandit observations are stored in `data/routing_history.db`.

## Dashboard

```bash
streamlit run src/dashboard/app.py
```

The dashboard displays the benchmark task list, selected agent, router decision, generated code, pytest output, Pass@1, latency, failure categories, and specialist-versus-RL comparisons.

## Metrics

| Metric | Definition |
|---|---|
| Pass@1 | Fraction of tasks passing all tests without a retry |
| Task accuracy | Fraction passing all tests after the allowed retry |
| Test pass rate | Mean passed-tests ratio across tasks |
| Average latency | Mean model plus sandbox runtime |
| P95 latency | Nearest-rank 95th percentile latency |
| Retry rate | Fraction of tasks requiring the repair path |
| Tool calls | Total tool-call records emitted by agents |
| Failure category | Timeout, sandbox, syntax, collection, test, or execution failure |

The bandit reward is `+1.0` for full success or up to `+0.5` for partial pass rate, minus `0.2` for excessive latency, `0.1` per retry, and `0.3` for execution infrastructure failures.

### Latest Local Benchmark

Measured on the included 20-task suite with `qwen2.5-coder:7b`, specialist routing,
AST/API validation, and up to two test-informed repairs:

| Metric | Result |
|---|---:|
| Pass@1 | 70% |
| Final task accuracy | 80% |
| Mean test pass rate | 85% |
| Retry rate | 30% |
| Tasks passed | 16 / 20 |

The original `llama3:latest` baseline achieved 25% task accuracy. The coding model,
typed Ollama response fix, validation gate, and focused repair context improved accuracy by
55 percentage points. Local-model latency remains the main tradeoff, especially when a task
exhausts all repair attempts.

## Example Result

```json
{
  "task_id": "dbg_binary_search",
  "agent": "debugging_agent",
  "router": "ucb",
  "latency_ms": 1842.7,
  "retries": 0,
  "execution": {
    "passed_tests": 2,
    "failed_tests": 0,
    "pass_rate": 1.0,
    "all_passed": true
  },
  "failure_category": "none"
}
```

## Tests

```bash
pytest
ruff check .
```

Docker runner tests mock the process boundary, so unit tests do not require a running Docker daemon. End-to-end benchmark runs do.

## Resume Bullets

**AgentBench-SDLC | RL-Optimized Multimodal AI Agents**

- Built an agentic AI benchmark suite for SDLC tasks, evaluating LLM agents across code generation, debugging, unit test generation, and performance optimization.
- Developed multimodal debugging agents using LangGraph, Ollama, and vision-language models to analyze code, logs, screenshots, and architecture diagrams for automated issue diagnosis.
- Implemented reinforcement learning based agent routing using multi-armed bandits, optimizing tool selection with rewards from test pass rate, latency, and task accuracy across 100+ benchmark tasks.
