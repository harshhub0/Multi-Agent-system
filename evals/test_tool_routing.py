"""Offline routing evals and mocked web search checks."""
import json
from pathlib import Path

from langchain_core.messages import AIMessage

from agent_system import tools
from agent_system.graph import classify_route

CASES = json.loads((Path(__file__).parent / "tool_routing_cases.json").read_text(encoding="utf-8"))

class GeneralFallbackModel:
    def invoke(self, messages):
        return AIMessage(content="general")

def test_five_tool_routing_cases():
    model = GeneralFallbackModel()
    assert len(CASES) == 5
    for case in CASES:
        assert classify_route(case["input"], model) == case["expected_route"], case["id"]

def test_calculator_handles_float_comparison_without_python_execution():
    assert tools.calculator.invoke({"expression":"0.1 + 0.2 == 0.3"}) == "False"

def test_web_search_returns_only_three_mocked_results(monkeypatch):
    mock_results = [
        {"title":f"Title {i}", "body":f"Snippet {i}", "href":f"https://example.test/{i}"}
        for i in range(1, 5)
    ]
    calls = []
    monkeypatch.setattr(tools, "_ddgs_text", lambda query: calls.append(query) or mock_results)
    result = tools.web_search.invoke({"query":"current exchange rate"})
    assert calls == ["current exchange rate"]
    assert result.count("URL:") == 3
    assert "Title 3" in result and "Snippet 3" in result and "https://example.test/3" in result
    assert "Title 4" not in result

def test_web_search_reports_timeout_and_provider_errors(monkeypatch):
    def timeout(_query):
        raise TimeoutError()
    monkeypatch.setattr(tools, "_ddgs_text", timeout)
    assert "timed out after 10 seconds" in tools.web_search.invoke({"query":"slow query"})

    class TimeoutException(Exception):
        pass
    monkeypatch.setattr(tools, "_ddgs_text", lambda _query: (_ for _ in ()).throw(TimeoutException()))
    assert "timed out after 10 seconds" in tools.web_search.invoke({"query":"provider timeout"})

    def failure(_query):
        raise RuntimeError("provider unavailable")
    monkeypatch.setattr(tools, "_ddgs_text", failure)
    message = tools.web_search.invoke({"query":"broken query"})
    assert "Web search failed (RuntimeError)" in message
    assert "provider unavailable" in message
