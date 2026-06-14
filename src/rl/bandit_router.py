from __future__ import annotations

import math
import random
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

ARMS = (
    "code_generation_agent",
    "debugging_agent",
    "test_generation_agent",
    "optimization_agent",
)

TASK_ARMS = {
    "code_generation": ("code_generation_agent", "debugging_agent"),
    "debugging": ("debugging_agent", "code_generation_agent"),
    "test_generation": ("test_generation_agent", "code_generation_agent"),
    "performance_optimization": ("optimization_agent", "code_generation_agent"),
}


@dataclass(slots=True)
class ArmStats:
    pulls: int = 0
    total_reward: float = 0.0

    @property
    def mean_reward(self) -> float:
        return self.total_reward / self.pulls if self.pulls else 0.0


class BanditRouter:
    def __init__(
        self,
        db_path: str | Path = "data/routing_history.db",
        *,
        strategy: str = "ucb",
        epsilon: float = 0.1,
        seed: int | None = None,
    ) -> None:
        if strategy not in {"epsilon_greedy", "ucb"}:
            raise ValueError("strategy must be 'epsilon_greedy' or 'ucb'")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.strategy = strategy
        self.epsilon = epsilon
        self.random = random.Random(seed)
        self._initialize()

    def select_arm(self, task_type: str | None = None) -> str:
        arms = TASK_ARMS.get(task_type, ARMS)
        stats = self.stats(task_type)
        preferred = arms[0]
        if stats[preferred].pulls == 0:
            return preferred
        untried = [arm for arm in arms if stats[arm].pulls == 0]
        if untried:
            return self.random.choice(untried)
        if self.strategy == "epsilon_greedy":
            if self.random.random() < self.epsilon:
                return self.random.choice(arms)
            return max(arms, key=lambda arm: stats[arm].mean_reward)

        total_pulls = sum(item.pulls for item in stats.values())
        return max(
            arms,
            key=lambda arm: stats[arm].mean_reward
            + math.sqrt(2 * math.log(total_pulls) / stats[arm].pulls),
        )

    def record(
        self,
        *,
        task_id: str,
        task_type: str,
        arm: str,
        reward: float,
        pass_rate: float,
        latency_ms: float,
        retries: int,
        execution_failed: bool,
    ) -> None:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm: {arm}")
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO routing_history
                (created_at, task_id, task_type, strategy, arm, reward, pass_rate,
                 latency_ms, retries, execution_failed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    datetime.now(UTC).isoformat(), task_id, task_type, self.strategy, arm,
                    reward, pass_rate, latency_ms, retries, int(execution_failed),
                ),
            )

    def stats(self, task_type: str | None = None) -> dict[str, ArmStats]:
        values = {arm: ArmStats() for arm in ARMS}
        with self._connect() as connection:
            if task_type is None:
                rows = connection.execute(
                    "SELECT arm, COUNT(*), COALESCE(SUM(reward), 0) "
                    "FROM routing_history GROUP BY arm"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT arm, COUNT(*), COALESCE(SUM(reward), 0) "
                    "FROM routing_history WHERE task_type = ? GROUP BY arm",
                    (task_type,),
                ).fetchall()
        for arm, pulls, reward in rows:
            if arm in values:
                values[arm] = ArmStats(pulls=int(pulls), total_reward=float(reward))
        return values

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS routing_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    task_type TEXT NOT NULL DEFAULT '',
                    strategy TEXT NOT NULL,
                    arm TEXT NOT NULL,
                    reward REAL NOT NULL,
                    pass_rate REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    retries INTEGER NOT NULL,
                    execution_failed INTEGER NOT NULL
                )"""
            )
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(routing_history)")
            }
            if "task_type" not in columns:
                connection.execute(
                    "ALTER TABLE routing_history ADD COLUMN task_type TEXT NOT NULL DEFAULT ''"
                )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)


def calculate_reward(
    *,
    pass_rate: float,
    all_tests_passed: bool,
    latency_ms: float,
    latency_threshold_ms: float,
    retries: int,
    execution_failed: bool,
) -> float:
    reward = 1.0 if all_tests_passed else 0.5 * max(0.0, min(pass_rate, 1.0))
    if latency_ms > latency_threshold_ms:
        reward -= 0.2
    reward -= 0.1 * retries
    if execution_failed:
        reward -= 0.3
    return round(reward, 4)
