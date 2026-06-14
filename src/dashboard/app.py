from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import streamlit as st

st.set_page_config(page_title="AgentBench-SDLC", page_icon="AB", layout="wide")
st.title("AgentBench-SDLC")
st.caption("RL-optimized multimodal agents for software development lifecycle tasks")

report_path = Path(st.sidebar.text_input("Benchmark report", "results/qwen_final.json"))
if not report_path.exists():
    st.info("Run a benchmark first, then point this dashboard at the generated JSON report.")
    st.code(
        "python -m src.benchmark.run --tasks tasks/ --router rl "
        "--model qwen2.5-coder:7b --output results/run.json"
    )
    st.stop()

payload: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
metrics = payload.get("metrics", {})
results = payload.get("results", [])

metric_columns = st.columns(4)
metric_columns[0].metric("Pass@1", f"{metrics.get('pass_at_1', 0):.1%}")
metric_columns[1].metric("Task accuracy", f"{metrics.get('task_accuracy', 0):.1%}")
metric_columns[2].metric("Avg latency", f"{metrics.get('average_latency_ms', 0):.0f} ms")
metric_columns[3].metric("P95 latency", f"{metrics.get('p95_latency_ms', 0):.0f} ms")

task_ids = [item["task_id"] for item in results]
selected_id = st.selectbox("Benchmark task", task_ids)
selected = next(item for item in results if item["task_id"] == selected_id)

left, right = st.columns(2)
with left:
    st.subheader("Routing")
    st.write(f"**Selected agent:** `{selected.get('agent')}`")
    st.write(f"**Router decision:** `{selected.get('router')}`")
    st.write(f"**Retries:** {selected.get('retries', 0)}")
    st.subheader("Generated code")
    st.code(selected.get("generated_code", ""), language="python")
with right:
    execution = selected.get("execution", {})
    st.subheader("Execution")
    st.metric("Test pass rate", f"{execution.get('pass_rate', 0):.1%}")
    st.metric("Latency", f"{selected.get('latency_ms', 0):.0f} ms")
    st.write(f"**Failure category:** `{selected.get('failure_category', 'unknown')}`")
    st.text_area(
        "pytest output",
        value=(execution.get("stdout", "") + "\n" + execution.get("stderr", "")).strip(),
        height=320,
    )

st.subheader("Failure categories")
st.bar_chart(metrics.get("failure_categories", {}))

st.subheader("Specialist agents vs RL router")
comparison: dict[str, dict[str, float]] = defaultdict(
    lambda: {"tasks": 0, "passes": 0, "latency": 0}
)
for item in results:
    label = "RL router" if item.get("router") in {"ucb", "epsilon_greedy"} else "Specialists"
    comparison[label]["tasks"] += 1
    comparison[label]["passes"] += int(item.get("execution", {}).get("all_passed", False))
    comparison[label]["latency"] += float(item.get("latency_ms", 0))
rows = []
for label, values in comparison.items():
    rows.append({
        "mode": label,
        "accuracy": values["passes"] / values["tasks"],
        "average_latency_ms": values["latency"] / values["tasks"],
    })
st.dataframe(rows, use_container_width=True)
