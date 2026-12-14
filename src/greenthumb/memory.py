import os
import uuid

import tiktoken
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, trim_messages

from greenthumb.logging_config import get_logger

load_dotenv()
logger = get_logger("memory")
STM_MAX_TOKENS = int(os.getenv("STM_MAX_TOKENS", "800"))


def get_encoder(model: str = "gpt-4o") -> tiktoken.Encoding:
    """Return the tiktoken encoder matching the specified OpenAI model.

    Args:
        model: OpenAI model identifier used to select the tokenizer.

    Returns:
        tiktoken.Encoding: Tokenizer encoding instance.
    """
    # CodeReview: expanded docstring with Args/Returns.
    return tiktoken.encoding_for_model(model)


def count_tokens(messages: list[BaseMessage], model: str = "gpt-4o-mini") -> int:
    """Count total tokens across a sequence of LangChain messages.

    Args:
        messages: Sequence of LangChain message objects.
        model: Model identifier used to load the tokenizer.

    Returns:
        int: Estimated total token count including per-message framing overhead.
    """
    # CodeReview: expanded docstring with Args/Returns.
    enc = get_encoder(model)
    return sum(len(enc.encode(str(m.content))) + 4 for m in messages)


class SessionManager:
    """In-memory Short-Term Memory manager with token-budget trimming."""

    def __init__(self, max_tokens: int = STM_MAX_TOKENS) -> None:
        """Initialize an empty session store with the given token budget.

        Args:
            max_tokens: Maximum number of tokens retained per session when trimming.
        """
        # CodeReview: fixed __init__ docstring so it no longer repeats the class docstring.
        self._store: dict[str, list[BaseMessage]] = {}
        self.max_tokens = max_tokens

    def get_serialized_history(self, session_id: str) -> list[dict[str, str]]:
        """Return the raw conversation history for a session as JSON-serializable dicts.

        Args:
            session_id: Unique session identifier.

        Returns:
            list[dict[str, str]]: Ordered list of {'role': ..., 'content': ...} entries.
        """
        return [
            {"role": m.type, "content": str(m.content)}
            for m in self._store.get(session_id, [])
        ]

    def create_session(self) -> str:
        """Create and register a new empty conversation session.

        Returns:
            str: Short 8-character unique session identifier.
        """
        sid = str(uuid.uuid4())[:8]
        self._store[sid] = []
        return sid

    def exists(self, sid: str) -> bool:
        """Check whether a session identifier exists in the store.

        Args:
            sid: Session identifier to check.

        Returns:
            bool: True if the session exists, False otherwise.
        """
        return sid in self._store

    def add_message(self, session_id: str, role: str, content: str) -> None:
        """Append a user or assistant message to the specified session history.

        Args:
            session_id: Target session identifier (created if missing).
            role: Message sender role ('user' for HumanMessage, otherwise AIMessage).
            content: Text content of the message.
        """
        if session_id not in self._store:
            self._store[session_id] = []
        msg = (
            HumanMessage(content=content)
            if role == "user"
            else AIMessage(content=content)
        )
        self._store[session_id].append(msg)

    def get_history(self, session_id: str) -> list[BaseMessage]:
        """Retrieve the token-trimmed LangChain message history for a session.

        Args:
            session_id: Session identifier whose history is requested.

        Returns:
            list[BaseMessage]: Trimmed recent messages starting on a HumanMessage.
        """
        messages = self._store.get(session_id, [])
        if not messages:
            logger.debug("No messages found for session ID: %s", session_id)
            return []

        logger.debug(
            "Retrieved %d messages for session ID: %s",
            len(messages),
            session_id,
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
