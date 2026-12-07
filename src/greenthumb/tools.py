import json
import re
from pathlib import Path

from langchain_core.tools import tool

from greenthumb.logging_config import get_logger
from greenthumb.rag import format_chunks, retrieve_from_kb

logger = get_logger("tools")

retrieved_sources_in_turn: list[str] = []

# Track sources retrieved and if escalation occurred, the chunks texts; format expected from RAGAS
retrieved_contexts_in_turn: list[str] = []

turn_state: dict[str, bool] = {"escalated": False}


def reset_turn_sources() -> None:
    """Clear sources collected during the previous agent turn."""
    retrieved_sources_in_turn.clear()
    retrieved_contexts_in_turn.clear()
    turn_state["escalated"] = False


def sanitize_input(query: str) -> str:
    """Sanitize user input to prevent injection attacks and limit length."""
    for c in ["'", '"', ";", "--", "/*", "*/"]:
        query = query.replace(c, "")
    return query.strip()[:100]


@tool
def search_catalog_kb(query: str) -> str:
    """Search the catalog knowledge base."""
    sanitized_query = sanitize_input(query)
    if not sanitized_query:
        logger.warning("Received empty or invalid query for catalog search.")
        return "Invalid query."

    # FIRST VERSION
    #chunks = retrieve_from_kb(sanitized_query, k=3)

    # Increased from k=3 to k=5 after RAGAS evaluation showed missed chunks on queries.
    # The above fix with the prompt adijusted to include more context, better RAGAS results.
    chunks = retrieve_from_kb(sanitized_query, k=5)    
    if not chunks:
        return "No results found."
    for c in chunks:
        # Track the sources of retrieved chunks to avoid duplicates in future queries within the same turn.
        # c["source"] is the file path of the markdown file from which the chunk was derived.
        if c["source"] not in retrieved_sources_in_turn:
            retrieved_sources_in_turn.append(c["source"])
        if c["text"] not in retrieved_contexts_in_turn:
            retrieved_contexts_in_turn.append(c["text"])
    return format_chunks(chunks)


@tool
def get_order_status(order_id: str) -> str:
    """Retrieve an order's status from the knowledge base."""
    sanitized_order_id = sanitize_input(order_id)
    if not sanitized_order_id:
        return "Invalid order ID."
    target = Path(__file__).parents[1] / "data" / "orders.json"
    with open(target, "r", encoding="utf-8") as f:
        orders = json.load(f)
    matches = re.findall(r"\d+", sanitized_order_id)
    polished_id = matches[0] if matches else sanitized_order_id
    order = next((o for o in orders if str(o["order_id"]) == polished_id), None)
    if not order:
        logger.info(f"Order ID '{polished_id}' not found in knowledge base.")
        return json.dumps(
            {"found": False, "error": f"Order '{polished_id}' not found."},
            ensure_ascii=False,
        )
    retrieved_contexts_in_turn.append(json.dumps(order, ensure_ascii=False))
    return json.dumps({"found": True, "order": order}, ensure_ascii=False)


@tool
def escalate_to_human(reason: str, order_id: str = "N/A") -> str:
    """Escalates the issue to a human agent."""
    sanitized_reason = sanitize_input(reason)
    sanitized_order_id = sanitize_input(order_id)

    if not sanitized_reason:
        return "Invalid escalation reason."

    log_message = f"Escalation requested: Reason: {sanitized_reason}, Order ID: {sanitized_order_id}"
    logger.info(log_message)
    turn_state["escalated"] = True
    return (
        f"Your request has been forwarded to a human agent. "
        f"Reason: {sanitized_reason}, Order ID: {sanitized_order_id}"
    )
