"""
test_main.py
------------
FastAPI endpoint tests using `TestClient`.

The real app builds a live OpenAI agent when `main.py` is imported, which would
cost money and need a network. So the fixture replaces `agent.build_agent` with
a tiny fake *before* importing `main`; the endpoint code itself
(`ChatRequest` validation, response model, session passing) is exercised for
real.

Covered:
  * valid requests (200 + reply),
  * the default and custom session id being forwarded to the agent,
  * invalid requests (422) and wrong methods (405),
  * the agent being built once at startup, not once per request.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest


class FakeBot:
    """Records calls and returns a deterministic reply, like the real agent."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def invoke(self, payload, config=None):  # noqa: ANN001
        self.calls.append({"payload": payload, "config": config})
        score = 92 if len(self.calls) % 2 else 61
        return {
            "input": payload["input"],
            "output": f"echo: {payload['input']}",
            "groundedness_score": score,
            "assessment_status": (
                "Highly supported" if score >= 90 else "Partially supported"
            ),
            "assessment_explanation": f"Evidence match score {score}.",
            "evidence_available": True,
        }


@pytest.fixture()
def api(monkeypatch):
    """
    Import `main.py` with a fake agent factory.

    `sys.modules.pop("main", ...)` makes each test import a fresh module, so the
    startup `build_agent()` call goes through the patched factory.
    """
    import agent
    from fastapi.testclient import TestClient

    fake_bot = FakeBot()
    builds = {"count": 0}

    def fake_build_agent():
        builds["count"] += 1
        return fake_bot

    monkeypatch.setattr(agent, "build_agent", fake_build_agent)
    sys.modules.pop("main", None)

    import main

    client = TestClient(main.app)
    yield SimpleNamespace(client=client, bot=fake_bot, builds=builds)

    sys.modules.pop("main", None)


# ---------------------------------------------------------------------------
# Valid requests
# ---------------------------------------------------------------------------


def test_root_reports_the_api_is_running(api):
    response = api.client.get("/")

    assert response.status_code == 200
    assert response.json() == {"status": "E-commerce Support Bot API is running"}


def test_chat_returns_a_reply(api):
    response = api.client.post("/chat", json={"message": "Where is ORD1004?"})

    assert response.status_code == 200
    assert response.json()["reply"] == "echo: Where is ORD1004?"
    assert response.json()["answer"] == "echo: Where is ORD1004?"
    assert response.json()["groundedness_score"] == 92
    assert response.json()["assessment_status"] == "Highly supported"
    assert response.json()["evidence_available"] is True


def test_chat_forwards_message_and_session_id(api):
    api.client.post(
        "/chat", json={"message": "hello", "session_id": "user-42"}
    )

    call = api.bot.calls[-1]
    assert call["payload"] == {"input": "hello"}
    assert call["config"] == {"configurable": {"session_id": "user-42"}}


def test_chat_uses_default_session_id_when_omitted(api):
    api.client.post("/chat", json={"message": "hello"})

    assert api.bot.calls[-1]["config"] == {
        "configurable": {"session_id": "default_user"}
    }


def test_response_preserves_reply_and_adds_assessment_fields(api):
    body = api.client.post("/chat", json={"message": "hi"}).json()

    assert set(body) == {
        "reply",
        "answer",
        "groundedness_score",
        "assessment_status",
        "assessment_explanation",
        "evidence_available",
    }


def test_chat_keeps_reply_if_assessment_fields_are_missing(api):
    api.bot.invoke = lambda payload, config=None: {
        "input": payload["input"],
        "output": "answer still returned",
    }

    response = api.client.post("/chat", json={"message": "question"})

    assert response.status_code == 200
    assert response.json()["reply"] == "answer still returned"
    assert response.json()["groundedness_score"] is None
    assert response.json()["assessment_status"] == "Assessment unavailable"


def test_agent_is_built_once_not_per_request(api):
    """The agent is expensive; main.py must build it at startup only."""
    api.client.post("/chat", json={"message": "one"})
    api.client.post("/chat", json={"message": "two"})

    assert api.builds["count"] == 1
    assert len(api.bot.calls) == 2


def test_different_sessions_are_forwarded_separately(api):
    api.client.post("/chat", json={"message": "A", "session_id": "alice"})
    api.client.post("/chat", json={"message": "B", "session_id": "bob"})

    sessions = [call["config"]["configurable"]["session_id"] for call in api.bot.calls]
    assert sessions == ["alice", "bob"]


# ---------------------------------------------------------------------------
# Invalid requests
# ---------------------------------------------------------------------------


def test_chat_rejects_missing_message(api):
    response = api.client.post("/chat", json={"session_id": "user-1"})

    assert response.status_code == 422
    assert api.bot.calls == []


def test_chat_rejects_missing_body(api):
    response = api.client.post("/chat")

    assert response.status_code == 422
    assert api.bot.calls == []


def test_chat_rejects_wrong_message_type(api):
    """`message` is a string; a number must be rejected, not coerced."""
    response = api.client.post("/chat", json={"message": 123})

    assert response.status_code == 422
    assert api.bot.calls == []


def test_chat_rejects_invalid_json(api):
    response = api.client.post(
        "/chat",
        content="this is not json",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert api.bot.calls == []


def test_chat_rejects_wrong_session_id_type(api):
    response = api.client.post(
        "/chat", json={"message": "hello", "session_id": 99}
    )

    assert response.status_code == 422
    assert api.bot.calls == []


def test_chat_only_accepts_post(api):
    response = api.client.get("/chat")

    assert response.status_code == 405
