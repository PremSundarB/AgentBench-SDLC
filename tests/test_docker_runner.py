from __future__ import annotations

import subprocess
from unittest.mock import patch

from src.sandbox.docker_runner import DockerRunner, _parse_pytest_counts


def test_parse_pytest_counts() -> None:
    assert _parse_pytest_counts("2 failed, 7 passed in 0.04s") == (7, 2)
    assert _parse_pytest_counts("1 error in 0.02s") == (0, 1)


@patch("src.sandbox.docker_runner.subprocess.run")
def test_runner_returns_structured_result(run_mock) -> None:
    run_mock.return_value = subprocess.CompletedProcess(
        args=[], returncode=0, stdout="2 passed in 0.03s\n", stderr=""
    )

    result = DockerRunner("python:test").run("x = 1", "def test_x(): assert True")

    assert result.all_passed
    assert result.passed_tests == 2
    command = run_mock.call_args.args[0]
    assert "--network=none" in command
    assert "python:test" in command


@patch("src.sandbox.docker_runner.subprocess.run")
def test_runner_handles_timeout(run_mock) -> None:
    run_mock.side_effect = subprocess.TimeoutExpired(cmd=["docker"], timeout=1, output="")

    result = DockerRunner().run("", "", timeout_seconds=1)

    assert result.timed_out
    assert result.exit_code == 124
    assert result.failed_tests == 1


@patch("src.sandbox.docker_runner.subprocess.run", side_effect=FileNotFoundError)
def test_runner_handles_missing_docker(_run_mock) -> None:
    result = DockerRunner().run("", "")
    assert result.exit_code == 127
    assert "not found" in result.stderr

