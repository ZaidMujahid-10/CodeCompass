import json
from types import SimpleNamespace

import pytest

from app.services.llm_service import (
    GeminiGenerationError,
    GeminiLLMService,
    NO_CONTEXT_ANSWER,
)


class FakeInteractions:
    def __init__(self, output_text=None, error=None):
        self.output_text = output_text
        self.error = error
        self.call_args = None
        self.called = False

    def create(self, **kwargs):
        self.called = True
        self.call_args = kwargs

        if self.error:
            raise self.error

        return SimpleNamespace(output_text=self.output_text)


class FakeGeminiClient:
    def __init__(self, output_text=None, error=None):
        self.interactions = FakeInteractions(
            output_text=output_text,
            error=error,
        )


@pytest.fixture
def contexts():
    return [
        {
            "source_id": "S1",
            "text": "The application uses Angular and .NET.",
            "filename": "Zaid_Resume.pdf",
            "page_number": 2,
            "chunk_index": 1,
        },
        {
            "source_id": "S2",
            "text": "The reporting module uses Elasticsearch.",
            "filename": "Interview prep gpt.pdf",
            "page_number": 8,
            "chunk_index": 12,
        },
    ]


def test_generate_answer_returns_structured_response(contexts):
    output = {
        "answer": "The application uses Angular and .NET [S1].",
        "citation_ids": ["S1"],
    }

    client = FakeGeminiClient(output_text=json.dumps(output))
    service = GeminiLLMService(client=client, model="test-model")

    result = service.generate_answer(
        question="Which technologies does the application use?",
        contexts=contexts,
    )

    assert result.answer == "The application uses Angular and .NET [S1]."
    assert result.citation_ids == ["S1"]
    assert client.interactions.called


def test_generate_answer_sends_context_and_response_schema(contexts):
    output = {
        "answer": "The application uses Angular and .NET [S1].",
        "citation_ids": ["S1"],
    }

    client = FakeGeminiClient(output_text=json.dumps(output))
    service = GeminiLLMService(client=client, model="test-model")

    service.generate_answer(
        question="Which technologies are used?",
        contexts=contexts,
    )

    call_args = client.interactions.call_args

    assert call_args["model"] == "test-model"
    assert "Which technologies are used?" in call_args["input"]
    assert "Zaid_Resume.pdf" in call_args["input"]
    assert "[S1]" in call_args["input"]
    assert call_args["response_format"]["mime_type"] == "application/json"
    assert call_args["store"] is False


def test_unknown_citation_ids_are_removed(contexts):
    output = {
        "answer": "Angular is used [S1]. An unrelated tool is used [S99].",
        "citation_ids": ["S1", "S99"],
    }

    client = FakeGeminiClient(output_text=json.dumps(output))
    service = GeminiLLMService(client=client)

    result = service.generate_answer("Which tools are used?", contexts)

    assert result.citation_ids == ["S1"]
    assert "[S99]" not in result.answer


def test_empty_context_returns_fallback_without_calling_gemini():
    client = FakeGeminiClient()
    service = GeminiLLMService(client=client)

    result = service.generate_answer(
        question="What is the project architecture?",
        contexts=[],
    )

    assert result.answer == NO_CONTEXT_ANSWER
    assert result.citation_ids == []
    assert client.interactions.called is False


def test_empty_question_raises_error():
    service = GeminiLLMService(client=FakeGeminiClient())

    with pytest.raises(ValueError, match="Question cannot be empty"):
        service.generate_answer("   ", [])


def test_invalid_context_raises_error():
    service = GeminiLLMService(client=FakeGeminiClient())

    with pytest.raises(ValueError, match="source_id"):
        service.generate_answer(
            question="What is this document about?",
            contexts=[{"text": "Some document content"}],
        )


def test_gemini_api_error_is_wrapped(contexts):
    client = FakeGeminiClient(error=RuntimeError("Simulated API failure"))
    service = GeminiLLMService(client=client)

    with pytest.raises(GeminiGenerationError, match="Gemini generation failed"):
        service.generate_answer("What technologies are used?", contexts)


def test_resolve_follow_up_question_uses_conversation_history():
    output = {
        "question": "Which technologies does Orchid Relay use?"
    }

    client = FakeGeminiClient(output_text=json.dumps(output))
    service = GeminiLLMService(client=client, model="test-model")

    history = [
        {
            "role": "user",
            "content": "What is Orchid Relay designed to monitor?",
        },
        {
            "role": "assistant",
            "content": (
                "Orchid Relay monitors delayed background jobs."
            ),
        },
    ]

    result = service.resolve_follow_up_question(
        question="Which technologies does it use?",
        conversation_history=history,
    )

    assert result == "Which technologies does Orchid Relay use?"

    call_args = client.interactions.call_args

    assert "Orchid Relay monitors delayed background jobs" in call_args["input"]
    assert "Which technologies does it use?" in call_args["input"]
    assert call_args["store"] is False


def test_resolve_follow_up_question_without_history_skips_gemini():
    client = FakeGeminiClient()
    service = GeminiLLMService(client=client)

    result = service.resolve_follow_up_question(
        question="What is BM25?",
        conversation_history=[],
    )

    assert result == "What is BM25?"
    assert client.interactions.called is False