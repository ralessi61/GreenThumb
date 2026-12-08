import asyncio

from fastapi import FastAPI, HTTPException

from greenthumb.agent import ask_greenthumb_agent, session_manager
from greenthumb.logging_config import get_logger
from greenthumb.models import ChatRequest
from greenthumb.rag import vectorstore

logger = get_logger("api")
AGENT_TIMEOUT_SECONDS = 30.0

app = FastAPI(
    title="GreenThumb Marketplace AI API",
    version="1.0.1",
)


@app.post("/chat")
async def chat(request: ChatRequest):
    """Endpoint to handle chat requests. It takes a ChatRequest object containing the message and session_id"""
    try:
        response, sid = await asyncio.wait_for(
            asyncio.to_thread(
                ask_greenthumb_agent, request.message, request.session_id
            ),
            timeout=AGENT_TIMEOUT_SECONDS,
        )
        return {
            "session_id": sid,
            **response.model_dump(),  # expand the response dictionary to include the model's output
        }
    except TimeoutError:
        logger.error(
            "Timeout while evaluating chat for session_id: %s", request.session_id
        )
        raise HTTPException(
            status_code=504,
            detail="Request timed out",
        )
    except Exception as ex:
        logger.exception("Error while evaluating chat.") #already register err details
        raise HTTPException(
            status_code=500,
            detail="Internal error.",
        ) from ex


@app.get("/health")
def health_check():
    """Health check endpoint to verify the service is running and the vector store is accessible."""
    return {
        "status": "ok",
        "service": "greenthumb-ai",
        "indexed_chunks": vectorstore._collection.count(),
    }


@app.get("/history/{session_id}")
def get_history(session_id: str):
    """Retrieve the serialized chat history for session_id from STM."""
    if not session_manager.exists(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    messages = session_manager.get_serialized_history(session_id)
    return {"session_id": session_id, "messages": messages}
