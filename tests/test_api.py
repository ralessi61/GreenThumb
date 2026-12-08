"""Integration tests for the GreenThumb FastAPI endpoints."""

from fastapi.testclient import TestClient

from greenthumb.api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    """GET /health returns status ok and a populated ChromaDB vector index."""
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] > 0


def test_history_unknown_session_returns_404() -> None:
    """GET /history/{session_id} returns 404 when the session does not exist."""
    res = client.get("/history/nonexistent-session")
    assert res.status_code == 404


def test_chat_rejects_empty_message() -> None:
    """POST /chat rejects blank messages with HTTP 422 via Pydantic validation."""
    res = client.post("/chat", json={"user_id": "tester", "message": "   "})
    assert res.status_code == 422


def test_chat_and_history_roundtrip() -> None:
    """POST /chat returns structured AgentResponse JSON and persists STM history."""
    payload = {
        "user_id": "marco",
        "message": "Quando arriva l'ordine 1042? Posso piantare adesso i bulbi di tulipano?",
    }
    res = client.post("/chat", json=payload)
    assert res.status_code == 200

    body = res.json()
    assert set(body.keys()) >= {
        "session_id",
        "answer",
        "confidence",
        "sources",
        "needs_human",
    }
    assert body["needs_human"] is False
    assert "guides/bulbi_autunnali.md" in body["sources"]
    assert "domani" in body["answer"].lower()

    sid = body["session_id"]
    hist_res = client.get(f"/history/{sid}")
    assert hist_res.status_code == 200
    hist_body = hist_res.json()
    assert hist_body["session_id"] == sid
    assert len(hist_body["messages"]) == 2
    assert hist_body["messages"][0]["role"] == "human"
    assert hist_body["messages"][1]["role"] == "ai"
