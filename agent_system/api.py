"""REST API for the multi-agent assistant."""

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from langgraph.types import Command

from .graph import build_graph, close_graph, conversation_thread_id
from .auth import authenticate, create_access_token, current_principal
from .cache import ResponseCache
from .controls import PerUserRateLimiter, PerUserTokenBudget, env_float, env_int
from .tasks import execute_chat_job, get_queue
from .observability import (
    configure_langsmith,
    elapsed_ms,
    metrics,
    tool_failures_from_chunk,
    usage_from_chunk,
)

logger = logging.getLogger("agent_system.observability")


class ThreadRequest(BaseModel):
    user_id: str = Field(default_factory=lambda: os.getenv("ASSISTANT_USER_ID", "default-user"))
    conversation_id: str = Field(default_factory=lambda: os.getenv("ASSISTANT_CONVERSATION_ID", "default"))


class ChatRequest(ThreadRequest):
    message: str = Field(min_length=1)


class ApproveRequest(ThreadRequest):
    approved: bool
    thread_id: str | None = None


class LoginRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()
    configure_langsmith()
    app.state.graph = build_graph()
    app.state.threads = {}
    app.state.rate_limiter = PerUserRateLimiter(
        env_int("ASTAPI_RATE_LIMIT_REQUESTS", 60),
        env_float("ASTAPI_RATE_LIMIT_WINDOW_SECONDS", 60),
    )
    app.state.token_budget = PerUserTokenBudget(env_int("ASTAPI_USER_TOKEN_BUDGET", 0))
    app.state.request_timeout = env_float("ASTAPI_REQUEST_TIMEOUT_SECONDS", 60)
    app.state.response_cache = ResponseCache()
    app.state.job_queue = get_queue()
    yield
    close_graph(app.state.graph)


app = FastAPI(title="astAPI Backend", lifespan=lifespan)


def _thread_id(request: ThreadRequest) -> str:
    try:
        return conversation_thread_id(request.user_id, request.conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _register_thread(request: Request, thread_id: str, user_id: str, conversation_id: str) -> None:
    request.app.state.threads[thread_id] = {
        "thread_id": thread_id,
        "user_id": user_id,
        "conversation_id": conversation_id,
    }


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump())
    if hasattr(value, "dict"):
        return _json_safe(value.dict())
    return str(value)


def _sse(event: str, data: Any) -> str:
    payload = json.dumps(_json_safe(data), ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _interrupt_payload(chunk: Any) -> dict[str, Any] | None:
    if isinstance(chunk, dict) and "__interrupt__" in chunk:
        interrupts = chunk["__interrupt__"]
        if interrupts:
            interrupt = interrupts[0]
            return getattr(interrupt, "value", interrupt)
    return None


def _answer_from_chunk(chunk: Any) -> str | None:
    if not isinstance(chunk, dict):
        return None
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
                return content
    return None


def _stream_graph(
    graph,
    input_data: Any,
    config: dict[str, Any],
    user_id: str | None = None,
    token_budget: PerUserTokenBudget | None = None,
    timeout_seconds: float = 60,
    cache: ResponseCache | None = None,
    cache_key: str | None = None,
):
    final_answer: str | None = None
    started = time.perf_counter()
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    try:
        for chunk in graph.stream(input_data, config=config, stream_mode="updates"):
            if time.perf_counter() - started > timeout_seconds:
                yield _sse("error", {"type": "RequestTimeout", "detail": "API request timed out"})
                return
            chunk_usage = usage_from_chunk(chunk)
            for key in usage:
                usage[key] += chunk_usage[key]
            for tool_name in tool_failures_from_chunk(chunk):
                metrics.record_tool_failure(tool_name)
                logger.warning("Tool failure observed", extra={"tool": tool_name})
            interrupt_payload = _interrupt_payload(chunk)
            if interrupt_payload is not None:
                yield _sse("approval_required", interrupt_payload)
                continue

            answer = _answer_from_chunk(chunk)
            if answer:
                final_answer = answer

            yield _sse("update", chunk)

        if final_answer:
            yield _sse("answer", {"content": final_answer})
            if cache is not None and cache_key is not None:
                cache.set(cache_key, final_answer)
        latency_ms = elapsed_ms(started)
        metrics.record_request(latency_ms, usage)
        if user_id is not None and token_budget is not None:
            used = token_budget.record(user_id, usage["total_tokens"])
            if token_budget.limit > 0 and used > token_budget.limit:
                yield _sse("error", {"type": "TokenBudgetExceeded", "detail": "User token budget exceeded"})
                return
        yield _sse("metrics", {"latency_ms": round(latency_ms, 2), "tokens": usage})
        yield _sse("done", {})
    except Exception as exc:
        yield _sse("error", {"type": type(exc).__name__})


def _enforce_usage_controls(request: Request, principal: dict) -> None:
    if not request.app.state.rate_limiter.allow(principal["sub"]):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Per-user rate limit exceeded",
        )
    budget: PerUserTokenBudget = request.app.state.token_budget
    if budget.exceeded(principal["sub"]):
        raise HTTPException(status_code=402, detail="Per-user token budget exceeded")


@app.get("/threads")
def list_threads(request: Request, principal: dict = Depends(current_principal)):
    threads = list(request.app.state.threads.values())
    threads = [thread for thread in threads if thread["user_id"] == principal["sub"] or principal["role"] == "admin"]
    return {"threads": threads}


@app.get("/observability/metrics")
def observability_metrics(principal: dict = Depends(current_principal)):
    if principal["role"] != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin role required")
    return metrics.snapshot()


@app.post("/threads", status_code=201)
def create_thread(payload: ThreadRequest, request: Request, principal: dict = Depends(current_principal)):
    payload.user_id = principal["sub"]
    thread_id = _thread_id(payload)
    _register_thread(request, thread_id, payload.user_id, payload.conversation_id)
    return request.app.state.threads[thread_id]


@app.post("/chat")
def chat(payload: ChatRequest, request: Request, principal: dict = Depends(current_principal)):
    payload.user_id = principal["sub"]
    _enforce_usage_controls(request, principal)
    thread_id = _thread_id(payload)
    _register_thread(request, thread_id, payload.user_id, payload.conversation_id)
    cache: ResponseCache = request.app.state.response_cache
    cache_key = cache.key(thread_id, payload.message, principal["tool_permissions"])
    cached_answer = cache.get(cache_key)
    if cached_answer is not None:
        return StreamingResponse(
            iter([_sse("answer", {"content": cached_answer}), _sse("done", {})]),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )
    config = {
        "recursion_limit": 12,
        "configurable": {
            "thread_id": thread_id,
            "allowed_tools": principal["tool_permissions"],
        },
    }
    stream = _stream_graph(
        request.app.state.graph,
        {"messages": [HumanMessage(content=payload.message)]},
        config,
        principal["sub"],
        request.app.state.token_budget,
        request.app.state.request_timeout,
        cache,
        cache_key,
    )
    return StreamingResponse(stream, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


class BackgroundChatRequest(ThreadRequest):
    message: str = Field(min_length=1)


@app.post("/jobs/chat", status_code=202)
def enqueue_chat(payload: BackgroundChatRequest, request: Request, principal: dict = Depends(current_principal)):
    payload.user_id = principal["sub"]
    thread_id = _thread_id(payload)
    _register_thread(request, thread_id, payload.user_id, payload.conversation_id)
    queue = request.app.state.job_queue
    if queue is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Background job queue unavailable")
    job = queue.enqueue(
        execute_chat_job,
        {
            "user_id": payload.user_id,
            "conversation_id": payload.conversation_id,
            "message": payload.message,
            "allowed_tools": principal["tool_permissions"],
        },
        job_timeout=max(60, int(request.app.state.request_timeout)),
        result_ttl=3600,
        failure_ttl=86400,
    )
    return {"job_id": job.id, "status": job.get_status()}


@app.get("/jobs/{job_id}")
def get_chat_job(job_id: str, request: Request, principal: dict = Depends(current_principal)):
    queue = request.app.state.job_queue
    if queue is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Background job queue unavailable")
    try:
        from rq.job import Job

        job = Job.fetch(job_id, connection=queue.connection)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc
    args = job.args or ()
    owner = args[0].get("user_id") if args and isinstance(args[0], dict) else None
    if owner != principal["sub"] and principal["role"] != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Job does not belong to authenticated user")
    return {
        "job_id": job.id,
        "status": job.get_status(),
        "result": job.result if job.is_finished else None,
    }


@app.post("/approve")
def approve(payload: ApproveRequest, request: Request, principal: dict = Depends(current_principal)):
    payload.user_id = principal["sub"]
    _enforce_usage_controls(request, principal)
    thread_id = payload.thread_id or _thread_id(payload)
    if thread_id != conversation_thread_id(principal["sub"], payload.conversation_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Thread does not belong to authenticated user")
    config = {
        "recursion_limit": 12,
        "configurable": {
            "thread_id": thread_id,
            "allowed_tools": principal["tool_permissions"],
        },
    }
    stream = _stream_graph(
        request.app.state.graph,
        Command(resume={"approved": payload.approved}),
        config,
        principal["sub"],
        request.app.state.token_budget,
        request.app.state.request_timeout,
    )
    return StreamingResponse(stream, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/auth/token", response_model=TokenResponse)
def login(payload: LoginRequest):
    claims = authenticate(payload.username, payload.password)
    return TokenResponse(access_token=create_access_token(claims))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
