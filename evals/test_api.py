from langchain_core.messages import AIMessage

from agent_system import api


class FakeGraph:
    def stream(self, input_data, config, stream_mode):
        yield {"general": {"messages": [AIMessage(content="API answer")]}}


def test_chat_streams_sse(monkeypatch):
    monkeypatch.setenv("ASTAPI_AUTH_ENABLED", "false")
    monkeypatch.setattr(api, "build_graph", lambda: FakeGraph())
    from fastapi.testclient import TestClient

    with TestClient(api.app) as client:
        response = client.post(
            "/chat",
            json={
                "user_id": "api-user",
                "conversation_id": "api-thread",
                "message": "Hello",
            },
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: answer" in response.text
    assert "API answer" in response.text


def test_threads_created_by_chat(monkeypatch):
    monkeypatch.setenv("ASTAPI_AUTH_ENABLED", "false")
    monkeypatch.setattr(api, "build_graph", lambda: FakeGraph())
    from fastapi.testclient import TestClient

    with TestClient(api.app) as client:
        response = client.post(
            "/chat",
            json={
                "user_id": "api-user",
                "conversation_id": "api-thread",
                "message": "Hello",
            },
        )
        assert response.status_code == 200
        threads = client.get("/threads", params={"user_id": "api-user"})

    assert threads.status_code == 200
    assert threads.json()["threads"][0]["conversation_id"] == "api-thread"


def test_chat_repeated_query_is_cached(monkeypatch):
    monkeypatch.setenv("ASTAPI_AUTH_ENABLED", "false")
    monkeypatch.setenv("ASTAPI_REDIS_ENABLED", "false")
    monkeypatch.setattr(api, "build_graph", lambda: FakeGraph())
    from fastapi.testclient import TestClient

    with TestClient(api.app) as client:
        first = client.post(
            "/chat",
            json={"conversation_id": "cached-thread", "message": "Cached question"},
        )
        second = client.post(
            "/chat",
            json={"conversation_id": "cached-thread", "message": "Cached question"},
        )

    assert first.status_code == 200
    assert second.status_code == 200
    assert "API answer" in second.text


def test_jwt_login_and_permission_claim(monkeypatch):
    monkeypatch.setenv("ASTAPI_AUTH_ENABLED", "true")
    monkeypatch.setenv("ASTAPI_JWT_SECRET", "test-secret-at-least-32-characters")
    monkeypatch.setenv(
        "ASTAPI_USERS_JSON",
        '{"alice":{"password":"secret","permissions":["calculator"],"role":"user"}}',
    )
    monkeypatch.setattr(api, "build_graph", lambda: FakeGraph())
    from fastapi.testclient import TestClient

    with TestClient(api.app) as client:
        login = client.post("/auth/token", json={"username": "alice", "password": "secret"})
        assert login.status_code == 200
        token = login.json()["access_token"]
        unauthorized = client.get("/threads")
        assert unauthorized.status_code == 401
        authorized = client.get("/threads", headers={"Authorization": f"Bearer {token}"})
        assert authorized.status_code == 200


def test_usage_and_tool_failure_observability_helpers():
    from langchain_core.messages import AIMessage, ToolMessage

    from agent_system.observability import tool_failures_from_chunk, usage_from_chunk

    message = AIMessage(content="answer")
    message.usage_metadata = {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16}
    failed = ToolMessage(content="Execution failed", name="run_python", tool_call_id="call-1", status="error")
    chunk = {"node": {"messages": [message, failed]}}

    assert usage_from_chunk(chunk) == {"input_tokens": 12, "output_tokens": 4, "total_tokens": 16}
    assert tool_failures_from_chunk(chunk) == ["run_python"]


def test_per_user_rate_limit_and_token_budget():
    from agent_system.controls import PerUserRateLimiter, PerUserTokenBudget

    limiter = PerUserRateLimiter(2, 60)
    assert limiter.allow("alice")
    assert limiter.allow("alice")
    assert not limiter.allow("alice")
    assert limiter.allow("bob")

    budget = PerUserTokenBudget(10)
    assert budget.record("alice", 6) == 6
    assert budget.remaining("alice") == 4
    assert budget.record("alice", 5) == 11
    assert budget.exceeded("alice")
