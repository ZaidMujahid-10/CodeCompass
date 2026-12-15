import pytest
from fastapi.testclient import TestClient

import app.api.routes.chat as chat_route
from app.main import app
from app.schemas.chat import ChatCitation, ChatResponse
from app.services.llm_service import GeminiGenerationError


client = TestClient(app)


class FakeRAGService:
    def __init__(self, error=None):
        self.error = error
        self.last_question = None
        self.last_limit = None

    def answer_question(self, question, limit=5, conversation_history=None):
        self.last_question = question
        self.last_limit = limit
        self.last_history = conversation_history or []

        if self.error:
            raise self.error

        return ChatResponse(
            answer="The application was migrated from Angular 17 to Angular 19 [S1].",
            citations=[
                ChatCitation(
                    source_id="S1",
                    filename="Interview prep gpt.pdf",
                    page_number=363,
                    chunk_index=428,
                    document_id="doc-001",
                    chunk_id="chunk-001",
                )
            ],
            retrieved_count=5,
        )


def test_chat_endpoint_returns_answer_and_citations(monkeypatch):
    fake_service = FakeRAGService()

    monkeypatch.setattr(
        chat_route,
        "get_rag_service",
        lambda: fake_service,
    )

    response = client.post(
        "/api/chat/ask",
        json={
            "question": "What Angular migration did I work on?",
            "limit": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "Angular 17" in data["answer"]
    assert data["retrieved_count"] == 5
    assert data["retrieval_method"] == "bm25"

    assert len(data["citations"]) == 1
    assert data["citations"][0]["source_id"] == "S1"
    assert data["citations"][0]["filename"] == "Interview prep gpt.pdf"
    assert data["citations"][0]["page_number"] == 363

    assert fake_service.last_question == "What Angular migration did I work on?"
    assert fake_service.last_limit == 5


def test_chat_endpoint_rejects_empty_question():
    response = client.post(
        "/api/chat/ask",
        json={"question": "   "},
    )

    assert response.status_code == 422


def test_chat_endpoint_rejects_invalid_limit():
    response = client.post(
        "/api/chat/ask",
        json={
            "question": "What is RAG?",
            "limit": 11,
        },
    )

    assert response.status_code == 422


def test_chat_endpoint_returns_502_when_gemini_fails(monkeypatch):
    fake_service = FakeRAGService(
        error=GeminiGenerationError("Simulated Gemini failure")
    )

    monkeypatch.setattr(
        chat_route,
        "get_rag_service",
        lambda: fake_service,
    )

    response = client.post(
        "/api/chat/ask",
        json={"question": "What is RAG?"},
    )

    assert response.status_code == 502
    assert "Answer generation failed" in response.json()["detail"]


def test_chat_endpoint_returns_500_for_unexpected_error(monkeypatch):
    fake_service = FakeRAGService(
        error=RuntimeError("Simulated internal failure")
    )

    monkeypatch.setattr(
        chat_route,
        "get_rag_service",
        lambda: fake_service,
    )

    response = client.post(
        "/api/chat/ask",
        json={"question": "What is RAG?"},
    )

    assert response.status_code == 500
    assert "Unable to process the question" in response.json()["detail"]


def test_chat_endpoint_forwards_conversation_history(monkeypatch):
    fake_service = FakeRAGService()

    monkeypatch.setattr(
        chat_route,
        "get_rag_service",
        lambda: fake_service,
    )

    history = [
        {
            "role": "user",
            "content": "What is Orchid Relay?",
        },
        {
            "role": "assistant",
            "content": "Orchid Relay monitors delayed background jobs.",
        },
    ]

    response = client.post(
        "/api/chat/ask",
        json={
            "question": "Which technologies does it use?",
            "limit": 5,
            "conversation_history": history,
        },
    )

    assert response.status_code == 200
    assert fake_service.last_history == history