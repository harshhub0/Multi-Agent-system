"""Specialist agents coordinated by a small LangGraph router."""
import os
import re
import json
import sys
from uuid import uuid4
from typing import Annotated, TypedDict
from typing import Callable, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, RetryPolicy, interrupt

from .tools import calculator, run_python, sql_query, web_search

TOOLS = [sql_query, web_search, calculator, run_python]
SYSTEM = "You are a careful assistant. Use the provided tools when useful. Never invent tool results. Explain failures plainly and give a concise answer."


def routing_hint(question: str) -> str | None:
    """Route obvious math and external-information requests without model ambiguity."""
    text = question.lower()
    if re.search(r"\b(run|execute)\s+(?:this\s+)?(?:python|code)\b", text):
        return "code"
    if re.search(r"\b(sql|database|inventory|products?\s+table|stock\s+levels?)\b", text):
        return "sql"
    if re.search(r"\b(current|currently|latest|today|recent|exchange rate|currency rate|weather|news|stock price|share price|population of|market price)\b", text):
        return "web"
    if re.search(r"\b(?:value of|what is|what's).{0,48}\b(?:constant|avogadro|gravitational|boltzmann|planck|speed of light|pi)\b", text):
        return "web"
    if re.search(r"\d\s*(?:\+|-|\*|/|%|==|<=|>=|<|>)|\b(?:what is|what's|how much is)\s+[-+]?\d+(?:\.\d+)?\s*[?.!]*$|\b(?:calculate|compute|evaluate|solve|multiply|multiplied|divided by|times|plus|minus|squared|square of|square root)\b", text):
        return "calculator"
    return None


def classify_route(question: str, model) -> str:
    hint = routing_hint(question)
    if hint:
        return hint
    prompt = [SystemMessage(content=(
        "Choose exactly one route label: sql, web, calculator, code, or general. "
        "Use calculator for arithmetic and calculations. Use web only when the question needs current or externally sourced facts "
        "(for example, exchange rates, current facts, or values of physical constants). "
        "Use sql for local inventory/database questions, code only when the user explicitly asks to run code, and general otherwise. "
        "Reply with only the label."
    )), HumanMessage(content=question)]
    label = str(model.invoke(prompt).content).strip().lower()
    return next((name for name in ("sql", "web", "calculator", "code") if name in label), "general")

class State(TypedDict):
    messages: Annotated[list, add_messages]
    route: str
    approved: bool

def conversation_thread_id(user_id: str, conversation_id: str) -> str:
    """Build a collision-resistant thread identifier scoped to a user."""
    if not user_id.strip() or not conversation_id.strip():
        raise ValueError("user_id and conversation_id must not be empty")
    return json.dumps([user_id, conversation_id], ensure_ascii=False, separators=(",", ":"))

def close_graph(graph) -> None:
    """Close the PostgreSQL context owned by a graph created by build_graph."""
    context = getattr(graph, "_postgres_context", None)
    if context is not None:
        context.__exit__(None, None, None)
        setattr(graph, "_postgres_context", None)

def build_graph(checkpointer=None):
    request_timeout = float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS", "60"))
    model_kwargs = {"temperature": 0, "request_timeout": request_timeout}
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), **model_kwargs)
    fallback_model = os.getenv("OPENAI_FALLBACK_MODEL")
    if fallback_model:
        model = model.with_fallbacks([
            ChatOpenAI(model=fallback_model, **model_kwargs),
        ])

    def router(state: State) -> dict:
        question = str(state["messages"][-1].content)
        return {"route": classify_route(question, model)}

    def agent_for(label: str):
        available_tools = {"sql": [sql_query], "web": [web_search], "calculator": [calculator], "code": [run_python], "general": TOOLS}
        def call(state: State, config: RunnableConfig):
            allowed = set(config.get("configurable", {}).get("allowed_tools", [tool.name for tool in TOOLS]))
            permitted = [tool for tool in available_tools[label] if tool.name in allowed]
            bound = model.bind_tools(permitted)
            msgs = [SystemMessage(content=SYSTEM + f" You are the {label} specialist.")] + state["messages"]
            return {"messages": [bound.invoke(msgs)]}
        return call

    def route(state: State) -> Literal["sql", "web", "calculator", "code", "general"]:
        return state["route"]

    def collaboration_agent(role: str, instructions: str):
        def call(state: State) -> dict:
            prompt = [
                SystemMessage(content=f"You are the {role}. {instructions}"),
                *state["messages"],
            ]
            return {"messages": [model.invoke(prompt)]}
        return call

    def research(state: State, config: RunnableConfig) -> dict:
        allowed = set(config.get("configurable", {}).get("allowed_tools", [tool.name for tool in TOOLS]))
        bound = model.bind_tools([web_search] if "web_search" in allowed else [])
        prompt = [
            SystemMessage(content=(
                "You are the research agent. Gather evidence relevant to the request. "
                "Use web_search when permitted and current or external facts are needed; otherwise answer with no tool call."
            )),
            *state["messages"],
        ]
        return {"messages": [bound.invoke(prompt)]}

    def after_research(state: State) -> Literal["research_tools", "analyst"]:
        return "research_tools" if getattr(state["messages"][-1], "tool_calls", None) else "analyst"

    def review(state: State) -> dict:
        prompt = [
            SystemMessage(content=(
                "You are the reviewer agent. Verify the analyst's conclusions against the available evidence. "
                "Identify unsupported claims, contradictions, and important omissions. Be concise."
            )),
            *state["messages"],
        ]
        return {"messages": [model.invoke(prompt)]}

    def synthesize(state: State) -> dict:
        prompt = [
            SystemMessage(content=(
                "You are the final response synthesizer. Produce one clear final answer for the user "
                "using the planner, research, analyst, and reviewer contributions. Do not mention internal "
                "agent names unless useful. Preserve uncertainty and distinguish evidence from inference."
            )),
            *state["messages"],
        ]
        return {"messages": [model.invoke(prompt)]}

    def after_agent(state: State, config: RunnableConfig) -> Literal["approval", "tools", "denied", "finish"]:
        calls = state["messages"][-1].tool_calls
        if not calls:
            return "finish"
        allowed = set(config.get("configurable", {}).get("allowed_tools", [tool.name for tool in TOOLS]))
        if any(call["name"] not in allowed for call in calls):
            return "denied"
        return "approval" if any(call["name"] == "run_python" for call in calls) else "tools"

    def request_approval(state: State) -> dict:
        calls = state["messages"][-1].tool_calls
        decision = interrupt({
            "kind": "tool_approval",
            "message": "Restricted Python execution requires approval.",
            "tool_calls": [{"name": call["name"], "args": call["args"]} for call in calls if call["name"] == "run_python"],
        })
        return {"approved": isinstance(decision, dict) and decision.get("approved") is True}

    def approval_route(state: State) -> Literal["tools", "denied"]:
        return "tools" if state.get("approved", False) else "denied"

    def deny_tool(state: State) -> dict:
        calls = state["messages"][-1].tool_calls
        if any(call["name"] == "run_python" for call in calls):
            return {"messages": [AIMessage(content="I did not run the Python code because tool permission was missing or approval was denied.")]}
        return {"messages": [AIMessage(content="The requested tool is not permitted for this user.")]}

    graph = StateGraph(State)
    graph.add_node("router", router, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.25, backoff_factor=2.0, max_interval=2.0))
    for name in ("sql", "web", "calculator", "code", "general"):
        graph.add_node(name, agent_for(name), retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.25, backoff_factor=2.0, max_interval=2.0))
    # Retry transient node failures with bounded exponential backoff. ToolNode also
    # converts expected tool exceptions into messages so the agent can recover.
    graph.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True), retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.25, backoff_factor=2.0, max_interval=2.0))
    graph.add_node("research_tools", ToolNode([web_search], handle_tool_errors=True), retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.25, backoff_factor=2.0, max_interval=2.0))
    graph.add_node("approval", request_approval)
    graph.add_node("denied", deny_tool)
    graph.add_node("planner", collaboration_agent(
        "planner",
        "Break the request into concrete sub-tasks, assumptions, and an ordered investigation plan.",
    ))
    graph.add_node("research", research)
    graph.add_node("analyst", collaboration_agent(
        "analyst",
        "Analyze the plan and research results, compare alternatives, and state conclusions and uncertainties.",
    ))
    graph.add_node("reviewer", review)
    graph.add_node("synthesizer", synthesize)
    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", route, {
        "sql": "sql",
        "web": "web",
        "calculator": "calculator",
        "code": "code",
        "general": "planner",
    })
    for name in ("sql", "web", "calculator", "code", "general"):
        if name != "general":
            graph.add_conditional_edges(name, after_agent, {"approval":"approval", "tools":"tools", "denied":"denied", "finish":END})
    graph.add_edge("planner", "research")
    graph.add_conditional_edges("research", after_research, {"research_tools":"research_tools", "analyst":"analyst"})
    graph.add_edge("research_tools", "research")
    graph.add_edge("analyst", "reviewer")
    graph.add_edge("reviewer", "synthesizer")
    graph.add_edge("synthesizer", END)
    graph.add_conditional_edges("approval", approval_route, {"tools":"tools", "denied":"denied"})
    graph.add_edge("denied", END)
    # Tool results return to the specialist; the recursion limit bounds repeated calls.
    def return_to_specialist(state: State):
        calls = []
        for message in reversed(state["messages"]):
            tool_calls = getattr(message, "tool_calls", None)
            if tool_calls:
                calls = tool_calls
                break
        name = calls[0]["name"] if calls else ""
        return {"sql_query":"sql", "web_search":"web", "calculator":"calculator", "run_python":"code"}.get(name, "general")
    graph.add_conditional_edges("tools", return_to_specialist, {n:n for n in ("sql", "web", "calculator", "code", "general")})
    postgres_context = None
    if checkpointer is None:
        database_url = os.getenv("POSTGRES_URI") or os.getenv("DATABASE_URL")
        if not database_url:
            raise RuntimeError("POSTGRES_URI or DATABASE_URL must be set to use persistent memory")
        postgres_context = PostgresSaver.from_conn_string(database_url)
        checkpointer = postgres_context.__enter__()
        try:
            checkpointer.setup()
        except Exception:
            postgres_context.__exit__(*sys.exc_info())
            raise

    compiled = graph.compile(checkpointer=checkpointer)
    if postgres_context is not None:
        setattr(compiled, "_postgres_context", postgres_context)
    return compiled

def ask(question: str, approval_handler: Callable[[dict], bool] | None = None, user_id: str = "default-user", conversation_id: str | None = None) -> str:
    """Run a request, pausing at risky calls until an approval callback confirms them."""
    graph = build_graph()
    try:
        thread_id = conversation_thread_id(user_id, conversation_id or str(uuid4()))
        config = {"recursion_limit": 12, "configurable": {"thread_id": thread_id}}
        result = graph.invoke({"messages": [HumanMessage(content=question)]}, config=config)
        while result.get("__interrupt__"):
            request = result["__interrupt__"][0].value
            if approval_handler is None:
                print(request["message"])
                for call in request["tool_calls"]:
                    print(f"Tool: {call['name']} | Arguments: {call['args']}")
                approved = input("Approve this tool call? [y/N] ").strip().lower() in {"y", "yes"}
            else:
                approved = bool(approval_handler(request))
            result = graph.invoke(Command(resume={"approved": approved}), config=config)
        return str(result["messages"][-1].content)
    finally:
        close_graph(graph)
