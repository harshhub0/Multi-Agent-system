"""Regression tests for the Python execution limits."""
import subprocess

from agent_system import tools
from agent_system.tools import CODE_OUTPUT_LIMIT, CODE_TIMEOUT_SECONDS, run_python

def test_infinite_loop_is_terminated():
    result = run_python.invoke({"code":"while True:\n    pass"})
    assert result == f"Execution timed out after {CODE_TIMEOUT_SECONDS} seconds"

def test_file_delete_attempt_is_blocked(tmp_path):
    target = tmp_path / "keep.txt"
    target.write_text("safe", encoding="utf-8")
    attack = f"import os\nos.remove({str(target)!r})"
    result = run_python.invoke({"code":attack})
    assert "Blocked syntax: Import" in result
    assert target.read_text(encoding="utf-8") == "safe"

def test_os_subprocess_and_network_imports_are_blocked():
    for module in ("os", "subprocess", "socket", "urllib.request"):
        result = run_python.invoke({"code":f"import {module}"})
        assert "Blocked syntax: Import" in result

def test_large_output_is_capped():
    result = run_python.invoke({"code":"for _ in range(5000):\n    print('xxxx')"})
    assert "output limit exceeded" in result
    assert len(result.encode("utf-8")) <= CODE_OUTPUT_LIMIT + 64

def test_extreme_string_repetition_is_rejected_before_execution():
    result = run_python.invoke({"code":"print('x' * 999999999999)"})
    assert result.startswith("Execution error: String repetition exceeds output limit")


def test_docker_sandbox_applies_isolation_limits(monkeypatch):
    captured = {}

    class FakeProcess:
        returncode = 0

        def communicate(self, source, timeout):
            captured["source"] = source
            captured["timeout"] = timeout
            return b"docker output", None

    def fake_popen(command, **kwargs):
        captured["command"] = command
        return FakeProcess()

    monkeypatch.setattr(tools, "_ensure_docker_image", lambda: None)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    result = tools._run_in_docker("print('ok')")

    assert result == "docker output"
    command = captured["command"]
    assert "--network" in command and "none" in command
    assert "--read-only" in command
    assert "--pids-limit" in command
    assert "--memory" in command
    assert "--cpus" in command
    assert "--security-opt" in command
    assert "--cap-drop" in command
