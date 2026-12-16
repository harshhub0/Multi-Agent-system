"""Deterministic, offline tool evals. Run with `pytest`."""
from agent_system import tools

def test_tool_evals():
    assert tools.run_python.invoke({"code":"19 * 23"}).strip() == "437"
    assert '"count": 3' in tools.sql_query.invoke({"query":"SELECT COUNT(*) AS count FROM products"})

def test_repeated_bad_sql_fails_cleanly():
    result = tools.sql_query.invoke({"query":"SELECT * FROM missing_table"})
    assert result.startswith("SQL error:")

def test_arithmetic_rejects_attribute_access():
    result = tools.run_python.invoke({"code":"(1).__class__"})
    assert result.startswith("Execution error: Blocked syntax")

def test_extreme_exponent_is_rejected_before_execution():
    result = tools.run_python.invoke({"code":"print(10 ** 1000000)"})
    assert result == "Execution error: Exponent must be between -100 and 100"
