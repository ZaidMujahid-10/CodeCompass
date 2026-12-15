from typing import Literal

from pydantic import BaseModel, Field, field_validator

class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Message content cannot be empty.")

        return value


class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="The question to ask the knowledge assistant.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of document chunks to retrieve.",
    )
    conversation_history: list[ChatHistoryMessage] = Field(
        default_factory=list,
        max_length=8,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty.")

        return value


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Message content cannot be empty.")

        return value


class ChatCitation(BaseModel):
    source_id: str
    filename: str
    page_number: int | None = None
    chunk_index: int | None = None
    document_id: str | None = None
    chunk_id: str | None = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[ChatCitation]
    retrieved_count: int
    retrieval_method: str = "bm25"