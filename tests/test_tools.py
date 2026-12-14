"""Tests for GreenThumb LangChain tools (sanitization, order lookup, RAG search, escalation, ContextVar)."""

import json
import threading
import time

from greenthumb.tools import (
    end_turn_state,
    escalate_to_human,
    get_order_status,
    sanitize_input,
    search_catalog_kb,
    start_turn_state,
)


def test_sanitize_input_normalizes_whitespace_preserves_italian_and_caps_length() -> (
    None
):
    """sanitize_input normalizes whitespace, preserves Italian apostrophes, and caps length."""
    # CodeReview: verify apostrophes are no longer stripped while length and newlines are normalized.
    cleaned = sanitize_input("  L'ordine 1042\n\tè in ritardo  ")
    assert cleaned == "L'ordine 1042 è in ritardo"
    assert len(sanitize_input("X" * 300, max_length=200)) == 200


def test_get_order_status_existing_order_and_masks_email() -> None:
    """Looking up order 1042 returns details ('domani') and masks customer_email PII."""
    state, token = start_turn_state()
    try:
        result = json.loads(get_order_status.invoke("1042"))
        assert result["found"] is True
        assert result["order"]["order_id"] == "1042"
        assert result["order"]["estimated_delivery"] == "domani"
        # CodeReview: verify customer email is redacted.
        assert result["order"]["customer_email"] == "m***@example.it"
        assert len(state.contexts) == 1
    finally:
        end_turn_state(token)


def test_get_order_status_handles_prefix_and_dirty_input() -> None:
    """Order IDs prefixed with '#' or noisy text are normalized via digit regex."""
    _, token = start_turn_state()
    try:
        result = json.loads(get_order_status.invoke("#1042'; DROP TABLE orders; --"))
        assert result["found"] is True
        assert result["order"]["order_id"] == "1042"
    finally:
        end_turn_state(token)


def test_get_order_status_missing_order_records_real_context() -> None:
    """Non-existent order IDs return found=False and record the real tool output as context."""
    state, token = start_turn_state()
    try:
        result = json.loads(get_order_status.invoke("9999"))
        assert result["found"] is False
        assert "9999" in result["error"]
        # CodeReview: real tool output is recorded so RAGAS never needs ground_truth fallback.
        assert len(state.contexts) == 1
        assert "9999" in state.contexts[0]
    finally:
        end_turn_state(token)


def test_search_catalog_kb_retrieves_relevant_source() -> None:
    """In-domain gardening queries retrieve relevant chunks and track real source paths."""
    state, token = start_turn_state()
    try:
        output = search_catalog_kb.invoke("Quando piantare i bulbi di tulipano?")
        assert "guides/bulbi_autunnali.md" in state.sources
        assert "Source: guides/bulbi_autunnali.md" in output
        assert len(state.contexts) > 0
    finally:
        end_turn_state(token)


def test_search_catalog_kb_filters_out_of_scope_query() -> None:
    """Out-of-scope queries return no chunks above threshold and record no sources."""
    state, token = start_turn_state()
    try:
        output = search_catalog_kb.invoke(
            "Quale scheda grafica GPU NVIDIA comprare per PyTorch?"
        )
        assert output == "No results found."
        assert state.sources == []
        assert state.contexts == []
    finally:
        end_turn_state(token)


def test_escalate_to_human_returns_confirmation() -> None:
    """escalate_to_human returns a confirmation and marks the active TurnState as escalated."""
    state, token = start_turn_state()
    try:
        output = escalate_to_human.invoke(
            {"reason": "L'ordine è fermo da 8 giorni", "order_id": "1050"}
        )
        assert "human agent" in output.lower()
        assert "1050" in output
        assert "L'ordine" in output
        assert state.escalated is True
    finally:
        end_turn_state(token)


def test_turn_state_isolated_across_concurrent_threads() -> None:
    """Two concurrent turns in separate threads do not contaminate each other's TurnState."""
    # CodeReview: regression test verifying ContextVar isolation under concurrent execution.
    results: dict[str, tuple[list[str], bool]] = {}

    def worker_a() -> None:
        state, token = start_turn_state()
        try:
            state.sources.append("guides/bulbi_autunnali.md")
            time.sleep(0.05)
            results["a"] = (list(state.sources), state.escalated)
        finally:
            end_turn_state(token)

    def worker_b() -> None:
        state, token = start_turn_state()
        try:
            time.sleep(0.02)
            escalate_to_human.invoke({"reason": "Test escalation", "order_id": "1050"})
            results["b"] = (list(state.sources), state.escalated)
        finally:
            end_turn_state(token)

    t1 = threading.Thread(target=worker_a)
    t2 = threading.Thread(target=worker_b)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert results["a"] == (["guides/bulbi_autunnali.md"], False)
    assert results["b"] == ([], True)
