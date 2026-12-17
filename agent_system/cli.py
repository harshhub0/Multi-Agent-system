"""Interactive terminal CLI for the multi-agent graph."""
import argparse
import json
import os
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from .graph import build_graph, close_graph, conversation_thread_id


def _show_new_tool_calls(result: dict, shown: set[str]) -> None:
    for message in result.get("messages", []):
        for call in getattr(message, "tool_calls", []):
            call_id = call.get("id") or f"{call['name']}:{json.dumps(call.get('args', {}), sort_keys=True)}"
            if call_id in shown:
                continue
            shown.add(call_id)
            args = json.dumps(call.get("args", {}), ensure_ascii=False)
            print(f"Tool call: {call['name']}({args})")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run the multi-agent assistant.")
    parser.add_argument("--user-id", default=os.getenv("ASSISTANT_USER_ID", "default-user"))
    parser.add_argument("--conversation-id", default=os.getenv("ASSISTANT_CONVERSATION_ID", "default"))
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Multi-agent assistant. Type 'exit' to quit.")
    try:
        graph = build_graph()
    except Exception as exc:
        print(f"Could not start assistant: {type(exc).__name__}")
        return

    try:
        thread_id = conversation_thread_id(args.user_id, args.conversation_id)
        while True:
            try:
                question = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break
            if question.lower() in {"exit", "quit"}:
                print("Goodbye.")
                break
            if not question:
                continue

            config = {"recursion_limit": 12, "configurable": {"thread_id": thread_id}}
            shown: set[str] = set()
            try:
                result = graph.invoke({"messages": [HumanMessage(content=question)]}, config=config)
                _show_new_tool_calls(result, shown)
                while result.get("__interrupt__"):
                    request = result["__interrupt__"][0].value
                    print(request.get("message", "Tool approval required."))
                    approved = input("Approve this tool call? [y/N] ").strip().lower() in {"y", "yes"}
                    result = graph.invoke(Command(resume={"approved": approved}), config=config)
                    _show_new_tool_calls(result, shown)
                print("Assistant>", result["messages"][-1].content)
            except (EOFError, KeyboardInterrupt):
                print("\nRequest stopped.")
            except Exception as exc:
                # Avoid dumping exception payloads that might contain request data.
                print(f"Request failed: {type(exc).__name__}")
    finally:
        close_graph(graph)


if __name__ == "__main__":
    main()
