from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from src.benchmark.models import ExecutionResult


class DockerRunner:
    """Run generated Python and pytest tests in a constrained Docker container."""

    def __init__(self, image: str | None = None) -> None:
        self.image = image or os.getenv(
            "AGENTBENCH_DOCKER_IMAGE", "agentbench-sandbox:latest"
        )

    def run(
        self,
        generated_code: str,
        visible_tests: str,
        hidden_tests: str = "",
        *,
        timeout_seconds: int = 10,
    ) -> ExecutionResult:
        with tempfile.TemporaryDirectory(prefix="agentbench-") as temp_dir:
            workdir = Path(temp_dir)
            (workdir / "solution.py").write_text(generated_code, encoding="utf-8")
            tests = f"{visible_tests.rstrip()}\n\n{hidden_tests.lstrip()}".strip() + "\n"
            (workdir / "test_solution.py").write_text(tests, encoding="utf-8")

            command = self._command(workdir)
            started = time.perf_counter()
            try:
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
                runtime_ms = (time.perf_counter() - started) * 1000
                passed, failed = _parse_pytest_counts(completed.stdout + completed.stderr)
                return ExecutionResult(
                    stdout=completed.stdout,
                    stderr=completed.stderr,
                    passed_tests=passed,
                    failed_tests=failed,
                    runtime_ms=runtime_ms,
                    exit_code=completed.returncode,
                )
            except subprocess.TimeoutExpired as exc:
                runtime_ms = (time.perf_counter() - started) * 1000
                stdout = _as_text(exc.stdout)
                stderr = _as_text(exc.stderr) + f"\nExecution timed out after {timeout_seconds}s."
                passed, failed = _parse_pytest_counts(stdout + stderr)
                return ExecutionResult(
                    stdout=stdout,
                    stderr=stderr.strip(),
                    passed_tests=passed,
                    failed_tests=max(failed, 1),
                    runtime_ms=runtime_ms,
                    exit_code=124,
                    timed_out=True,
                )
            except FileNotFoundError:
                return ExecutionResult(
                    stdout="",
                    stderr=(
                        "Docker executable was not found. Install Docker and ensure it is on PATH."
                    ),
                    passed_tests=0,
                    failed_tests=1,
                    runtime_ms=(time.perf_counter() - started) * 1000,
                    exit_code=127,
                )

    def _command(self, workdir: Path) -> list[str]:
        return [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--memory=256m",
            "--cpus=1.0",
            "--pids-limit=128",
            "--read-only",
            "--tmpfs=/tmp:rw,noexec,nosuid,size=64m",
            "--mount",
            f"type=bind,source={workdir},target=/workspace,readonly",
            "--workdir=/workspace",
            self.image,
            "python",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "test_solution.py",
        ]


def _as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def _parse_pytest_counts(output: str) -> tuple[int, int]:
    passed_matches = re.findall(r"(\d+) passed", output)
    failed_matches = re.findall(r"(\d+) failed", output)
    error_matches = re.findall(r"(\d+) errors?", output)
    passed = int(passed_matches[-1]) if passed_matches else 0
    failed = int(failed_matches[-1]) if failed_matches else 0
    errors = int(error_matches[-1]) if error_matches else 0
    return passed, failed + errors
