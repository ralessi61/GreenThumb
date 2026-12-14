import json
import re
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.tools import tool

from greenthumb.logging_config import get_logger
from greenthumb.rag import format_chunks, retrieve_from_kb

logger = get_logger("tools")


# CodeReview: replaced module-level globals (retrieved_sources_in_turn, retrieved_contexts_in_turn,
# turn_state) with a per-request TurnState stored in a ContextVar so concurrent FastAPI requests
# executed via asyncio.to_thread never overwrite each other's state.
@dataclass
class TurnState:
    """Per-request mutable state tracked during a single agent turn."""

    sources: list[str] = field(default_factory=list)
    contexts: list[str] = field(default_factory=list)
    escalated: bool = False


_current_turn_state: ContextVar[TurnState | None] = ContextVar(
    "greenthumb_turn_state", default=None
)


def start_turn_state() -> tuple[TurnState, Token[TurnState | None]]:
    """Create and bind a fresh TurnState to the current async/thread execution context.

    Returns:
        tuple[TurnState, Token]: The newly created TurnState and its ContextVar reset token.
    """
    state = TurnState()
    token = _current_turn_state.set(state)
    return state, token


def end_turn_state(token: Token[TurnState | None]) -> None:
    """Restore the previous TurnState ContextVar binding at the end of a turn.

    Args:
        token: Token returned by start_turn_state().
    """
    _current_turn_state.reset(token)


def get_turn_state() -> TurnState:
    """Return the active TurnState for the current execution context.

    If a tool is invoked standalone outside ask_greenthumb_agent (e.g., in unit tests),
    a default TurnState is lazily created in the current context.

    Returns:
        TurnState: Active per-turn state instance.
    """
    state = _current_turn_state.get()
    if state is None:
        state = TurnState()
        _current_turn_state.set(state)
    return state


def sanitize_input(text: str, max_length: int = 200) -> str:
    """Normalize and length-cap untrusted tool input without corrupting Italian text.

    Args:
        text: Raw input string passed to a tool.
        max_length: Maximum allowed character length.

    Returns:
        str: Trimmed, single-line normalized string capped at max_length characters.
    """
    # CodeReview: removed SQL-specific character stripping (', --, ;) because no SQL DB
    # is used and stripping apostrophes corrupted Italian text (e.g. "l'ordine" -> "lordine").
    normalized = re.sub(r"[\r\n\t]+", " ", text).strip()
    return normalized[:max_length]


def _mask_email(email: str) -> str:
    """Mask an email address to avoid exposing raw PII in unauthenticated order lookups.

    Args:
        email: Raw email string from orders.json.

    Returns:
        str: Redacted email string (e.g. 'm***@example.it').
    """
    # CodeReview: mitigate unauthenticated PII disclosure in get_order_status.
    if "@" not in email:
        return "***"
    local, domain = email.split("@", 1)
    prefix = local[0] if local else "*"
    return f"{prefix}***@{domain}"


@tool
def search_catalog_kb(query: str) -> str:
    """Search the GreenThumb Markdown knowledge base for products, guides, and policies.

    Args:
        query: Natural-language query describing the product, gardening issue, or policy.

    Returns:
        str: Formatted relevant chunks with Source headers, or a 'No results found.' message.
    """
    sanitized_query = sanitize_input(query)
    if not sanitized_query:
        logger.warning("Received empty or invalid query for catalog search.")
        return "Invalid query."

    # Increased from k=3 to k=5 after RAGAS v1 evaluation showed missed chunks on multi-part queries
    chunks = retrieve_from_kb(sanitized_query, k=5)
    if not chunks:
        return "No results found."

    state = get_turn_state()  # CodeReview: per-request isolated ContextVar state
    for c in chunks:
        if c["source"] not in state.sources:
            state.sources.append(c["source"])
        if c["text"] not in state.contexts:
            state.contexts.append(c["text"])
    return format_chunks(chunks)


@tool
def get_order_status(order_id: str) -> str:
    """Retrieve an order's status and items from the local orders.json archive.

    Args:
        order_id: Order identifier supplied by the user (digits are extracted via regex).

    Returns:
        str: JSON payload containing order status details (with PII masked) or an error message.
    """
    # CodeReview: fixed docstring (reads from orders.json, not from the knowledge base).
    sanitized_order_id = sanitize_input(order_id, max_length=50)
    if not sanitized_order_id:
        return "Invalid order ID."

    target = Path(__file__).parents[1] / "data" / "orders.json"
    with open(target, "r", encoding="utf-8") as f:
        orders = json.load(f)

    matches = re.findall(r"\d+", sanitized_order_id)
    polished_id = matches[0] if matches else sanitized_order_id
    order = next((o for o in orders if str(o["order_id"]) == polished_id), None)

    state = get_turn_state()  # CodeReview: per-request isolated ContextVar state
    if not order:
        logger.info("Order ID '%s' not found in orders archive.", polished_id)
        not_found_payload = json.dumps(
            {"found": False, "error": f"Order '{polished_id}' not found."},
            ensure_ascii=False,
        )
        # CodeReview: record real tool output even when not found so RAGAS never needs ground_truth fallback.
        state.contexts.append(not_found_payload)
        return not_found_payload

    # CodeReview: minimize PII exposure (mask email; in production enforce authenticated user_id ownership).
    safe_order = {
        **order,
        "customer_email": _mask_email(str(order.get("customer_email", ""))),
    }
    payload = json.dumps({"found": True, "order": safe_order}, ensure_ascii=False)
    state.contexts.append(json.dumps(safe_order, ensure_ascii=False))
    return payload


@tool
def escalate_to_human(reason: str, order_id: str = "N/A") -> str:
    """Escalate a critical, high-value, or out-of-scope issue to a human Customer Care agent.

    Args:
        reason: Concise explanation of why human intervention is required.
        order_id: Optional related order identifier (defaults to 'N/A').

    Returns:
        str: Confirmation message acknowledging that the ticket was forwarded.
    """
    sanitized_reason = sanitize_input(reason, max_length=300)
    sanitized_order_id = sanitize_input(order_id, max_length=50)

    if not sanitized_reason:
        return "Invalid escalation reason."

    logger.info(
        "Escalation requested: Reason: %s, Order ID: %s",
        sanitized_reason,
        sanitized_order_id,
    )
    state = get_turn_state()  # CodeReview: per-request isolated ContextVar state
    state.escalated = True
    return (
        f"Your request has been forwarded to a human agent. "
        f"Reason: {sanitized_reason}, Order ID: {sanitized_order_id}"
    )
