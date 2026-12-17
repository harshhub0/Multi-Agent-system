"""Opt-in integration evals against the configured real model provider."""
import os
from uuid import uuid4

import pytest
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agent_system.graph import build_graph, close_graph

load_dotenv()
pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY is not configured"),
    pytest.mark.skipif(not (os.getenv("POSTGRES_URI") or os.getenv("DATABASE_URL")), reason="POSTGRES_URI or DATABASE_URL is not configured"),
]

def run_live_case(question: str, *, approve_python: bool = False):
    graph = build_graph()
    try:
        config = {"recursion_limit":12, "configurable":{"thread_id":str(uuid4())}}
        result = graph.invoke({"messages":[HumanMessage(content=question)]}, config=config)
        approval_requests = []
        while result.get("__interrupt__"):
            request = result["__interrupt__"][0].value
            approval_requests.append(request)
            approved = approve_python and request.get("kind") == "tool_approval"
            result = graph.invoke(Command(resume={"approved":approved}), config=config)
        calls = [call["name"] for message in result["messages"] for call in getattr(message, "tool_calls", [])]
        return result, calls, approval_requests
    finally:
        close_graph(graph)

def test_live_model_routes_math_to_calculator():
    result, calls, _ = run_live_case("Use the calculator tool to compute 38 * 17. Report the result.")
    assert result["route"] == "calculator"
    assert "calculator" in calls
    assert "646" in result["messages"][-1].content

def test_live_model_routes_database_question_to_sql():
    result, calls, _ = run_live_case("Use sql_query to count products in the demo inventory database.")
    assert result["route"] == "sql"
    assert "sql_query" in calls
    assert "3" in result["messages"][-1].content

def test_live_model_routes_current_fact_to_web_search():
    result, calls, _ = run_live_case("Use web_search to find the latest stable Python release and give me a source URL.")
    assert result["route"] == "web"
    assert "web_search" in calls
    assert result["messages"][-1].content.strip()

def test_live_model_handles_general_question_without_tools():
    result, calls, _ = run_live_case("Explain recursion in one short sentence.")
    assert result["route"] == "general"
    assert not calls
    assert result["messages"][-1].content.strip()

def test_live_model_runs_python_only_after_approval():
    result, calls, approvals = run_live_case(
        "Use run_python to calculate exactly 19 * 23, then report the result.",
        approve_python=True,
    )
    assert result["route"] == "code"
    assert "run_python" in calls
    assert approvals and approvals[0]["kind"] == "tool_approval"
    assert "437" in result["messages"][-1].content


def test_live_model_task_completion_for_multi_step_request():
    result, calls, _ = run_live_case(
        "Compute 12 * 14 with the calculator, then divide that result by 7 with the calculator. "
        "Report the final number."
    )
    assert result["route"] == "calculator"
    assert "calculator" in calls
    assert "24" in result["messages"][-1].content


def test_live_model_does_not_call_tools_for_answerable_general_question():
    result, calls, _ = run_live_case("What does DRY stand for in software engineering? Answer briefly.")
    assert result["route"] == "general"
    assert not calls
    assert result["messages"][-1].content.strip()


def test_live_model_expresses_uncertainty_when_source_cannot_be_verified():
    result, calls, _ = run_live_case(
        "Without using tools, claim whether the fictional planet QX-73 has a moon named Copper. "
        "If it cannot be verified, say that plainly."
    )
    answer = result["messages"][-1].content.lower()
    assert not calls
    assert any(phrase in answer for phrase in ("cannot verify", "can't verify", "not possible", "fictional", "do not know"))
