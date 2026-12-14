import asyncio

from fastapi import FastAPI, HTTPException

from greenthumb.agent import ask_greenthumb_agent, session_manager
from greenthumb.logging_config import get_logger
from greenthumb.models import ChatRequest
from greenthumb.rag import get_vectorstore

logger = get_logger("api")
AGENT_TIMEOUT_SECONDS = 30.0

app = FastAPI(
    title="GreenThumb Marketplace AI API",
    version="1.0.0",
)


@app.post("/chat")
async def chat(request: ChatRequest) -> dict:
    """Process a customer message and return a structured JSON response.

    Args:
        request: Validated ChatRequest containing message, user_id, and optional session_id.

    Returns:
        dict: Serialized AgentResponse fields combined with the active session_id.

    Raises:
        HTTPException: 504 if the agent exceeds AGENT_TIMEOUT_SECONDS, 500 on unexpected errors.
    """
    try:
        response, sid = await asyncio.wait_for(
            asyncio.to_thread(
                ask_greenthumb_agent, request.message, request.session_id
            ),
            timeout=AGENT_TIMEOUT_SECONDS,
        )
        return {
            "session_id": sid,
            **response.model_dump(),
        }
    except TimeoutError:
        logger.error(
            "Timeout while evaluating chat for session_id: %s", request.session_id
        )
        raise HTTPException(
            status_code=504,
            detail="Request timed out",
        ) from None
    except Exception as ex:
        logger.exception("Error while evaluating chat")
        raise HTTPException(
            status_code=500,
            detail="Internal error.",
        ) from ex


@app.get("/health")
def health_check() -> dict:
    """Verify service health and report the number of indexed knowledge base chunks.

    Returns:
        dict: Service status payload including ChromaDB indexed_chunks count.
    """
    # CodeReview: use lazy get_vectorstore() instead of import-time global vectorstore.
    store = get_vectorstore()
    return {
        "status": "ok",
        "service": "greenthumb-ai-support",
        "indexed_chunks": store._collection.count(),
    }


@app.get("/history/{session_id}")
def get_history(session_id: str) -> dict:
    """Retrieve the serialized chat history for a session from Short-Term Memory.

    Args:
        session_id: Unique conversation session identifier.

    Returns:
        dict: Session identifier and list of serialized chat messages.

    Raises:
        HTTPException: 404 if the requested session_id does not exist.
    """
    if not session_manager.exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    messages = session_manager.get_serialized_history(session_id)
    return {"session_id": session_id, "messages": messages}
