"""Unit tests for Short-Term Memory (SessionManager and token-based trimming)."""

from langchain_core.messages import HumanMessage

from greenthumb.memory import SessionManager, count_tokens


def test_session_lifecycle_and_empty_history(session_manager: SessionManager) -> None:
    """Creating a session registers it and returns an empty history initially."""
    sid = session_manager.create_session()
    assert session_manager.exists(sid) is True
    assert session_manager.exists("nonexistent") is False
    assert session_manager.get_history(sid) == []
    assert session_manager.get_serialized_history(sid) == []


def test_trimming_respects_token_budget_and_starts_on_human(
    session_manager: SessionManager,
) -> None:
    """get_history trims older messages to stay within max_tokens and start on HumanMessage."""
    sid = session_manager.create_session()
    for i in range(1, 7):
        session_manager.add_message(
            sid,
            "user",
            f"Domanda {i}: posso piantare adesso i bulbi di tulipano sul balcone?",
        )
        session_manager.add_message(
            sid,
            "assistant",
            f"Risposta {i}: i bulbi di tulipano vanno piantati in autunno tra ottobre e novembre.",
        )

    serialized = session_manager.get_serialized_history(sid)
    trimmed = session_manager.get_history(sid)

    assert len(serialized) == 12
    assert 0 < len(trimmed) < len(serialized)
    assert count_tokens(trimmed) <= session_manager.max_tokens
    assert isinstance(trimmed[0], HumanMessage)


def test_serialized_history_format(session_manager: SessionManager) -> None:
    """get_serialized_history returns JSON-friendly dicts with role and content."""
    sid = session_manager.create_session()
    session_manager.add_message(sid, "user", "Ciao")
    session_manager.add_message(sid, "assistant", "Benvenuto su GreenThumb!")

    history = session_manager.get_serialized_history(sid)
    assert history == [
        {"role": "human", "content": "Ciao"},
        {"role": "ai", "content": "Benvenuto su GreenThumb!"},
    ]
