"""Offline graph integration eval using a fake model (no API calls)."""
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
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
    graph = graph_module.build_graph(checkpointer=MemorySaver())
    config = {"configurable":{"thread_id":"graph-approval-allow"}}
    result = graph.invoke({"messages":[{"role":"user", "content":"Run Python code to calculate 19 times 23"}]}, config=config)
    assert result["__interrupt__"][0].value["kind"] == "tool_approval"
    result = graph.invoke(Command(resume={"approved":True}), config=config)
    assert result["messages"][-1].content == "The result is 437."

def test_graph_denies_risky_tool_without_running_it(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-eval-placeholder")
    monkeypatch.setattr(graph_module, "ChatOpenAI", lambda **kwargs: FakeModel())
    graph = graph_module.build_graph(checkpointer=MemorySaver())
    config = {"configurable":{"thread_id":"graph-approval-deny"}}
    result = graph.invoke({"messages":[{"role":"user", "content":"Run Python code to calculate 19 times 23"}]}, config=config)
    result = graph.invoke(Command(resume={"approved":False}), config=config)
    assert result["messages"][-1].content.endswith("approval was denied.")

def test_conversation_thread_ids_isolate_users_and_conversations():
    ids = {
        graph_module.conversation_thread_id("user-a", "conversation-1"),
        graph_module.conversation_thread_id("user-b", "conversation-1"),
        graph_module.conversation_thread_id("user-a", "conversation-2"),
    }

    assert len(ids) == 3


def test_general_request_runs_collaboration_pipeline(monkeypatch):
    class CollaborationModel:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            text = " ".join(str(getattr(message, "content", "")) for message in messages).lower()
            if "choose exactly one route label" in text:
                return AIMessage(content="general")
            if "you are the planner" in text:
                return AIMessage(content="Plan: inspect, compare, and conclude.")
            if "you are the research agent" in text:
                return AIMessage(content="Research: no external evidence required.")
            if "you are the analyst" in text:
                return AIMessage(content="Analysis: the evidence supports a cautious conclusion.")
            if "you are the reviewer" in text:
                return AIMessage(content="Review: conclusions are supported and caveats are clear.")
            return AIMessage(content="Final synthesized answer.")

    monkeypatch.setenv("OPENAI_API_KEY", "sk-eval-placeholder")
    monkeypatch.setattr(graph_module, "ChatOpenAI", lambda **kwargs: CollaborationModel())
    graph = graph_module.build_graph(checkpointer=MemorySaver())
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "Compare two approaches and recommend one."}]},
        {"configurable": {"thread_id": "collaboration-general"}},
    )

    assert result["messages"][-1].content == "Final synthesized answer."
