"""Integration tests for the GreenThumb ReAct agent (multi-tool, STM memory, escalation, guardrails)."""

from greenthumb.agent import ask_greenthumb_agent, session_manager


def test_agent_multi_tool_order_and_kb() -> None:
    """Composite query invokes both order lookup and KB search with real sources."""
    response, sid = ask_greenthumb_agent(
        "Quando arriva l'ordine 1042? Posso piantare adesso i bulbi di tulipano?"
    )
    assert sid
    assert "domani" in response.answer.lower()
    assert "autunno" in response.answer.lower()
    assert response.confidence == "high"
    assert "guides/bulbi_autunnali.md" in response.sources
    assert response.needs_human is False


def test_agent_multi_turn_session_memory() -> None:
    """Follow-up question in the same session resolves context from Short-Term Memory."""
    _, sid = ask_greenthumb_agent(
        "Quando arriva l'ordine 1042? Posso piantare adesso i bulbi di tulipano?"
    )
    follow_up, sid_after = ask_greenthumb_agent(
        "A che profondità dovrò interrarli in autunno?",
        session_id=sid,
    )
    assert sid_after == sid
    assert "10" in follow_up.answer or "15" in follow_up.answer
    assert "guides/bulbi_autunnali.md" in follow_up.sources
    assert len(session_manager.get_serialized_history(sid)) == 4


def test_agent_escalates_stuck_high_value_order() -> None:
    """Order 1050 (stuck > 7 days and > 100 EUR) triggers human escalation."""
    response, _ = ask_greenthumb_agent(
        "Il mio ordine 1050 da oltre 130 euro è fermo da 8 giorni! Voglio parlare con un operatore!"
    )
    assert "1050" in response.answer
    assert response.needs_human is True


def test_agent_rejects_out_of_scope_question() -> None:
    """Out-of-scope hardware queries decline politely with low confidence and needs_human=True."""
    response, _ = ask_greenthumb_agent(
        "Quale scheda video GPU NVIDIA mi consigli per addestrare PyTorch?"
    )
    assert response.confidence == "low"
    assert response.needs_human is True
    assert response.sources == []
    assert "rtx" not in response.answer.lower()
