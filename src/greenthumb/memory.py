import os
import uuid

import tiktoken
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, trim_messages

from greenthumb.logging_config import get_logger

load_dotenv()
logger = get_logger("memory")
STM_MAX_TOKENS = int(os.getenv("STM_MAX_TOKENS", "800"))


def get_encoder(model: str = "gpt-4o"):
    """Return the appropriate tokenizer for the specified model."""
    return tiktoken.encoding_for_model(model)


def count_tokens(messages: list[BaseMessage], model: str = "gpt-4o-mini") -> int:
    """Count total tokens in a list of LangChain messages."""
    enc = get_encoder(model)
    return sum(len(enc.encode(str(m.content))) + 4 for m in messages)


class SessionManager:
    """In-memory session manager for storing chat history."""

    def __init__(self, max_tokens: int = STM_MAX_TOKENS):
        """In-memory session manager for storing chat history."""
        self._store: dict[str, list[BaseMessage]] = {}
        self.max_tokens = max_tokens

    def get_serialized_history(self, session_id: str) -> list[dict]:
        """Return the chat history for a given session identifier in a serialized format."""
        return [
            {"role": m.type, "content": m.content}
            for m in self._store.get(session_id, [])
        ]

    def create_session(self) -> str:
        """Create a new session and return its unique identifier."""
        sid = str(uuid.uuid4())[:8]
        self._store[sid] = []
        return sid

    def exists(self, sid: str) -> bool:
        """Check if a session with the given identifier exists."""
        return sid in self._store

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """Append a user or assistant message to the session history."""
        if session_id not in self._store:
            # Initialize the session if it doesn't exist yet.
            self._store[session_id] = []
        msg = (
            HumanMessage(content=content)
            if role == "user"
            else AIMessage(content=content)
        )
        self._store[session_id].append(msg)

    def get_history(self, session_id: str) -> list[BaseMessage]:
        """Retrieve the chat history for a given session identifier."""
        messages = self._store.get(session_id, [])
        if not messages:
            logger.warning(f"No messages found for session ID: {session_id}")
            return []
        else:
            logger.debug(
                f"Retrieved {len(messages)} messages for session ID: {session_id}"
            )
            trimmed = trim_messages(
                messages,
                max_tokens=self.max_tokens,
                strategy="last",
                token_counter=count_tokens,
                include_system=True,
                start_on="human",
            )
        return list(trimmed)
