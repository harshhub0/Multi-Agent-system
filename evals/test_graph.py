"""Offline graph integration eval using a fake model (no API calls)."""
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.types import Command

from agent_system import graph as graph_module

class FakeModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if isinstance(messages[0], SystemMessage) and "Classify" in messages[0].content:
            return AIMessage(content="code")
        if messages[-1].type == "tool":
            return AIMessage(content="The result is 437.")
        return AIMessage(content="", tool_calls=[{
            "name":"run_python", "args":{"code":"19 * 23"}, "id":"eval-call-1", "type":"tool_call"
        }])

def test_graph_routes_executes_tool_and_returns_answer(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-eval-placeholder")
    monkeypatch.setattr(graph_module, "ChatOpenAI", lambda **kwargs: FakeModel())
    graph = graph_module.build_graph()
    config = {"configurable":{"thread_id":"graph-approval-allow"}}
    result = graph.invoke({"messages":[{"role":"user", "content":"Run Python code to calculate 19 times 23"}]}, config=config)
    assert result["__interrupt__"][0].value["kind"] == "tool_approval"
    result = graph.invoke(Command(resume={"approved":True}), config=config)
    assert result["messages"][-1].content == "The result is 437."

def test_graph_denies_risky_tool_without_running_it(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-eval-placeholder")
    monkeypatch.setattr(graph_module, "ChatOpenAI", lambda **kwargs: FakeModel())
    graph = graph_module.build_graph()
    config = {"configurable":{"thread_id":"graph-approval-deny"}}
    result = graph.invoke({"messages":[{"role":"user", "content":"Run Python code to calculate 19 times 23"}]}, config=config)
    result = graph.invoke(Command(resume={"approved":False}), config=config)
    assert result["messages"][-1].content.endswith("approval was denied.")
