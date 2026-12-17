"""Application-level tracing, usage, latency, and tool-failure metrics."""

import logging
import os
import threading
import time
from collections import defaultdict


logger = logging.getLogger("agent_system.observability")


class MetricsCollector:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests = 0
        self.latency_ms = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.tool_failures = defaultdict(int)

    def record_request(self, latency_ms: float, usage: dict[str, int]) -> None:
        with self.lock:
            self.requests += 1
            self.latency_ms += latency_ms
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)
            self.total_tokens += usage.get("total_tokens", 0)

    def record_tool_failure(self, tool_name: str) -> None:
        with self.lock:
            self.tool_failures[tool_name] += 1

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "requests": self.requests,
                "average_latency_ms": round(self.latency_ms / self.requests, 2) if self.requests else 0,
                "tokens": {
                    "input": self.input_tokens,
                    "output": self.output_tokens,
                    "total": self.total_tokens,
                },
                "tool_failures": dict(sorted(self.tool_failures.items())),
            }


metrics = MetricsCollector()


def configure_langsmith() -> None:
    """Map explicit application env values to LangSmith/LangChain tracing variables."""
    api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    tracing = os.getenv("LANGSMITH_TRACING") or os.getenv("LANGCHAIN_TRACING_V2")
    if api_key:
        os.environ.setdefault("LANGSMITH_API_KEY", api_key)
        os.environ.setdefault("LANGCHAIN_API_KEY", api_key)
    if tracing:
        os.environ.setdefault("LANGSMITH_TRACING", tracing)
        os.environ.setdefault("LANGCHAIN_TRACING_V2", tracing)
    if os.getenv("LANGSMITH_PROJECT"):
        os.environ.setdefault("LANGCHAIN_PROJECT", os.environ["LANGSMITH_PROJECT"])


def usage_from_message(message: object) -> dict[str, int]:
    usage = getattr(message, "usage_metadata", None)
    if not isinstance(usage, dict):
        usage = getattr(message, "response_metadata", {}).get("token_usage", {})
    if not isinstance(usage, dict):
        return {}

    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0))
    total_tokens = usage.get("total_tokens", input_tokens + output_tokens)
    return {
        "input_tokens": int(input_tokens or 0),
        "output_tokens": int(output_tokens or 0),
        "total_tokens": int(total_tokens or 0),
    }


def usage_from_chunk(chunk: object) -> dict[str, int]:
    total = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if not isinstance(chunk, dict):
        return total
    for node_value in chunk.values():
        if not isinstance(node_value, dict):
            continue
        for message in node_value.get("messages", []) or []:
            usage = usage_from_message(message)
            for key in total:
                total[key] += usage.get(key, 0)
    return total


def tool_failures_from_chunk(chunk: object) -> list[str]:
    failures = []
    if not isinstance(chunk, dict):
        return failures
    for node_value in chunk.values():
        if not isinstance(node_value, dict):
            continue
        for message in node_value.get("messages", []) or []:
            if getattr(message, "type", None) != "tool":
                continue
            name = getattr(message, "name", "") or "unknown"
            content = str(getattr(message, "content", "")).lower()
            status = getattr(message, "status", None)
            if status == "error" or "error" in content or "failed" in content or "timed out" in content:
                failures.append(name)
    return failures


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
