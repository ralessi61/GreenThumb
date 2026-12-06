"""Unit tests for Pydantic request and structured response models."""

import pytest
from pydantic import ValidationError

from greenthumb.models import AgentResponse, ChatRequest


def test_chat_request_defaults_and_stripping() -> None:
    """ChatRequest defaults user_id to 'guest' and strips surrounding whitespace."""
    req = ChatRequest(message="  Quando arriva l'ordine 1042?  ")
    assert req.user_id == "guest"
    assert req.session_id is None
    assert req.message == "Quando arriva l'ordine 1042?"


def test_chat_request_truncates_long_message() -> None:
    """Messages longer than 500 characters are truncated to protect the server."""
    req = ChatRequest(user_id="marco", message="A" * 1000)
    assert len(req.message) == 500


def test_chat_request_rejects_empty_message() -> None:
    """Blank or whitespace-only messages raise a Pydantic ValidationError."""
    with pytest.raises(ValidationError):
        ChatRequest(user_id="marco", message="   ")


def test_chat_request_rejects_empty_user_id() -> None:
    """Blank user_id raises a Pydantic ValidationError."""
    with pytest.raises(ValidationError):
        ChatRequest(user_id="   ", message="Ciao")


def test_agent_response_low_confidence_forces_human_escalation() -> None:
    """Low confidence must automatically enforce needs_human=True."""
    resp = AgentResponse(
        answer="Non ho trovato informazioni nella knowledge base.",
        confidence="low",
        sources=[],
        needs_human=False,
    )
    assert resp.needs_human is True


def test_agent_response_high_confidence_preserves_fields() -> None:
    """Valid high-confidence structured output keeps sources and needs_human=False."""
    resp = AgentResponse(
        answer="L'ordine 1042 arriva domani.",
        confidence="high",
        sources=["guides/bulbi_autunnali.md"],
        needs_human=False,
    )
    assert resp.confidence == "high"
    assert resp.sources == ["guides/bulbi_autunnali.md"]
    assert resp.needs_human is False
