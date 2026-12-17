from langchain_core.messages import AIMessage

from agent_system import api


class FakeGraph:
    def stream(self, input_data, config, stream_mode):
        yield {"general": {"messages": [AIMessage(content="API answer")]}}


def test_chat_streams_sse(monkeypatch):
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
