from typing import Literal, Self

from pydantic import BaseModel, Field, field_validator, model_validator


class ChatRequest(BaseModel):
    """Body of POST /chat."""

    user_id: str = "guest"
    session_id: str | None = None
    message: str

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        """Reject an empty message and cap its length."""
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Message cannot be empty")
        return cleaned[:500]

    @field_validator("user_id")
    @classmethod
    def validate_user_id(cls, v: str) -> str:
        """Reject a blank user id."""
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("user_id cannot be empty")
        return cleaned


class AgentResponse(BaseModel):
    """Structured answer returned by the agent."""

    answer: str
    confidence: Literal["high", "medium", "low"]
    sources: list[str] = Field(default_factory=list)
    needs_human: bool = False

    @model_validator(mode="after")
    def validate_response(self) -> Self:
        """Force human escalation when confidence is low."""
        if self.confidence == "low":
            self.needs_human = True
        return self
