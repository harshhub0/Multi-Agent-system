"""REST API for the multi-agent assistant."""

import json
import os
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
    app.state.graph = build_graph()
    app.state.threads = {}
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


def _stream_graph(graph, input_data: Any, config: dict[str, Any]):
    final_answer: str | None = None
    try:
        for chunk in graph.stream(input_data, config=config, stream_mode="updates"):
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
        yield _sse("done", {})
    except Exception as exc:
        yield _sse("error", {"type": type(exc).__name__})


@app.get("/threads")
def list_threads(request: Request, principal: dict = Depends(current_principal)):
    threads = list(request.app.state.threads.values())
    threads = [thread for thread in threads if thread["user_id"] == principal["sub"] or principal["role"] == "admin"]
    return {"threads": threads}


@app.post("/threads", status_code=201)
def create_thread(payload: ThreadRequest, request: Request, principal: dict = Depends(current_principal)):
    payload.user_id = principal["sub"]
    thread_id = _thread_id(payload)
    _register_thread(request, thread_id, payload.user_id, payload.conversation_id)
    return request.app.state.threads[thread_id]


@app.post("/chat")
def chat(payload: ChatRequest, request: Request, principal: dict = Depends(current_principal)):
    payload.user_id = principal["sub"]
    thread_id = _thread_id(payload)
    _register_thread(request, thread_id, payload.user_id, payload.conversation_id)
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
    )
    return StreamingResponse(stream, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/approve")
def approve(payload: ApproveRequest, request: Request, principal: dict = Depends(current_principal)):
    payload.user_id = principal["sub"]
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
    )
    return StreamingResponse(stream, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/auth/token", response_model=TokenResponse)
def login(payload: LoginRequest):
    claims = authenticate(payload.username, payload.password)
    return TokenResponse(access_token=create_access_token(claims))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
