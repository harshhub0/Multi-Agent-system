"""Redis/RQ background chat tasks."""

import os


QUEUE_NAME = "astapi-jobs"


def get_queue():
    if os.getenv("ASTAPI_REDIS_ENABLED", "true").lower() in {"0", "false", "no"}:
        return None
    try:
        import redis
        from rq import Queue

        connection = redis.Redis.from_url(
            os.getenv("ASTAPI_REDIS_URL", "redis://localhost:6379/0"),
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )
        connection.ping()
        return Queue(QUEUE_NAME, connection=connection)
    except Exception:
        return None


def execute_chat_job(payload: dict) -> dict:
    from dotenv import load_dotenv
    from langchain_core.messages import HumanMessage

    from .cache import ResponseCache
    from .graph import build_graph, close_graph, conversation_thread_id

    load_dotenv()
    graph = build_graph()
    config = {
        "recursion_limit": 12,
        "configurable": {
            "thread_id": conversation_thread_id(payload["user_id"], payload["conversation_id"]),
            "allowed_tools": payload["allowed_tools"],
        },
    }
    final_answer = None
    try:
        for chunk in graph.stream(
            {"messages": [HumanMessage(content=payload["message"])]},
            config=config,
            stream_mode="updates",
        ):
            if not isinstance(chunk, dict):
                continue
            for value in chunk.values():
                if not isinstance(value, dict):
                    continue
                messages = value.get("messages")
                if not messages:
                    continue
                message = messages[-1]
                if getattr(message, "type", None) == "ai" or message.__class__.__name__.startswith("AI"):
                    content = getattr(message, "content", None)
                    if isinstance(content, str) and content:
                        final_answer = content
        if final_answer is None:
            return {"status": "failed", "error": "No final answer produced"}

        cache = ResponseCache()
        cache.set(
            ResponseCache.key(config["configurable"]["thread_id"], payload["message"], payload["allowed_tools"]),
            final_answer,
        )
        return {"status": "completed", "answer": final_answer}
    finally:
        close_graph(graph)
