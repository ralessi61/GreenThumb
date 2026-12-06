"""Tests for GreenThumb LangChain tools (sanitization, order lookup, RAG search, escalation)."""

import json

from greenthumb.tools import (
    escalate_to_human,
    get_order_status,
    reset_turn_sources,
    retrieved_sources_in_turn,
    sanitize_input,
    search_catalog_kb,
)


def test_sanitize_input_removes_sql_chars_and_caps_length() -> None:
    """sanitize_input strips dangerous SQL delimiters and caps strings at 100 chars."""
    dirty = "1042'; DROP TABLE orders; --"
    cleaned = sanitize_input(dirty)
    assert "'" not in cleaned
    assert ";" not in cleaned
    assert "--" not in cleaned
    assert len(sanitize_input("X" * 200)) == 100


def test_get_order_status_existing_order() -> None:
    """Looking up order 1042 returns its details and expected delivery ('domani')."""
    result = json.loads(get_order_status.invoke("1042"))
    assert result["found"] is True
    assert result["order"]["order_id"] == "1042"
    assert result["order"]["estimated_delivery"] == "domani"


def test_get_order_status_handles_prefix_and_injection() -> None:
    """Order IDs prefixed with '#' or injection payloads are normalized safely."""
    result = json.loads(get_order_status.invoke("#1042'; DROP TABLE orders; --"))
    assert result["found"] is True
    assert result["order"]["order_id"] == "1042"


def test_get_order_status_missing_order() -> None:
    """Non-existent order IDs return found=False with an explicit error message."""
    result = json.loads(get_order_status.invoke("9999"))
    assert result["found"] is False
    assert "9999" in result["error"]


def test_search_catalog_kb_retrieves_relevant_source() -> None:
    """In-domain gardening queries retrieve relevant chunks and track real source paths."""
    reset_turn_sources()
    output = search_catalog_kb.invoke("Quando piantare i bulbi di tulipano?")
    assert "guides/bulbi_autunnali.md" in retrieved_sources_in_turn
    assert "Source: guides/bulbi_autunnali.md" in output


def test_search_catalog_kb_filters_out_of_scope_query() -> None:
    """Out-of-scope queries return no chunks above threshold and record no sources."""
    reset_turn_sources()
    output = search_catalog_kb.invoke(
        "Quale scheda grafica GPU NVIDIA comprare per PyTorch?"
    )
    assert output == "No results found."
    assert retrieved_sources_in_turn == []


def test_escalate_to_human_returns_confirmation() -> None:
    """escalate_to_human returns a confirmation containing the sanitized reason and order ID."""
    output = escalate_to_human.invoke(
        {"reason": "Order stuck 8 days", "order_id": "1050"}
    )
    assert "human agent" in output.lower()
    assert "1050" in output
