"""Regression tests for the child-process Python execution limits."""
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
