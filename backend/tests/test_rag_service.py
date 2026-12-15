import pytest

from app.services.llm_service import GeneratedAnswer, NO_CONTEXT_ANSWER
from app.services.rag_service import RAGService


class FakeBM25Service:
    def __init__(self, results=None):
        self.results = results or []
        self.last_query = None
        self.last_limit = None

    def search(self, query, limit=5):
        self.last_query = query
        self.last_limit = limit
        return self.results[:limit]


class FakeLLMService:
    def __init__(self, generated_answer=None):
        self.generated_answer = generated_answer or GeneratedAnswer(
            answer=NO_CONTEXT_ANSWER,
            citation_ids=[],
        )
        self.last_question = None
        self.last_contexts = None

    def generate_answer(self, question, contexts):
        self.last_question = question
        self.last_contexts = contexts
        return self.generated_answer

    def resolve_follow_up_question(self, question, conversation_history):
        self.last_history = conversation_history

        return self.resolved_question or question


@pytest.fixture
def retrieval_results():
    return [
        {
            "chunk_id": "chunk-001",
            "score": 8.51,
            "text": "The application was migrated from Angular 17 to Angular 19.",
            "metadata": {
                "document_id": "doc-001",
                "filename": "Interview prep gpt.pdf",
                "page_number": 363,
                "chunk_index": 428,
            },
        },
        {
            "chunk_id": "chunk-002",
            "score": 7.92,
            "text": "The migration covered more than 15 LMS modules.",
            "metadata": {
                "document_id": "doc-002",
                "filename": "Zaid_Resume.pdf",
                "page_number": 2,
                "chunk_index": 1,
            },
        },
    ]


def test_rag_service_retrieves_context_and_generates_answer(
    retrieval_results,
):
    bm25 = FakeBM25Service(retrieval_results)
    llm = FakeLLMService(
        GeneratedAnswer(
            answer="The application was migrated to Angular 19 [S1].",
            citation_ids=["S1"],
        )
    )

    service = RAGService(
        bm25_service=bm25,
        llm_service=llm,
    )

    result = service.answer_question(
        "What Angular migration did the application undergo?",
        limit=2,
    )

    assert bm25.last_query == (
        "What Angular migration did the application undergo?"
    )
    assert bm25.last_limit == 2

    assert llm.last_question == bm25.last_query
    assert len(llm.last_contexts) == 2

    assert result.answer == (
        "The application was migrated to Angular 19 [S1]."
    )
    assert result.retrieved_count == 2
    assert result.retrieval_method == "bm25"


def test_rag_service_assigns_source_ids_in_retrieval_order(
    retrieval_results,
):
    bm25 = FakeBM25Service(retrieval_results)
    llm = FakeLLMService()

    service = RAGService(bm25, llm)

    service.answer_question("Angular migration")

    assert llm.last_contexts[0]["source_id"] == "S1"
    assert llm.last_contexts[1]["source_id"] == "S2"

    assert llm.last_contexts[0]["filename"] == (
        "Interview prep gpt.pdf"
    )
    assert llm.last_contexts[1]["filename"] == "Zaid_Resume.pdf"


def test_rag_service_maps_citations_to_actual_document_metadata(
    retrieval_results,
):
    bm25 = FakeBM25Service(retrieval_results)
    llm = FakeLLMService(
        GeneratedAnswer(
            answer="The migration covered more than 15 modules [S2].",
            citation_ids=["S2"],
        )
    )

    service = RAGService(bm25, llm)

    result = service.answer_question("How many modules were migrated?")

    assert len(result.citations) == 1

    citation = result.citations[0]

    assert citation.source_id == "S2"
    assert citation.filename == "Zaid_Resume.pdf"
    assert citation.page_number == 2
    assert citation.chunk_index == 1
    assert citation.document_id == "doc-002"
    assert citation.chunk_id == "chunk-002"


def test_rag_service_does_not_return_uncited_sources(
    retrieval_results,
):
    bm25 = FakeBM25Service(retrieval_results)
    llm = FakeLLMService(
        GeneratedAnswer(
            answer="The migration used Angular 19 [S1].",
            citation_ids=["S1"],
        )
    )

    service = RAGService(bm25, llm)

    result = service.answer_question("Which Angular version was used?")

    assert len(result.citations) == 1
    assert result.citations[0].source_id == "S1"


def test_rag_service_handles_empty_retrieval():
    bm25 = FakeBM25Service([])
    llm = FakeLLMService()

    service = RAGService(bm25, llm)

    result = service.answer_question("What is the project architecture?")

    assert result.answer == NO_CONTEXT_ANSWER
    assert result.citations == []
    assert result.retrieved_count == 0
    assert llm.last_contexts == []


def test_rag_service_rejects_empty_question():
    service = RAGService(
        bm25_service=FakeBM25Service(),
        llm_service=FakeLLMService(),
    )

    with pytest.raises(ValueError, match="Question cannot be empty"):
        service.answer_question("   ")


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_rag_service_rejects_invalid_limit(limit):
    service = RAGService(
        bm25_service=FakeBM25Service(),
        llm_service=FakeLLMService(),
    )

    with pytest.raises(ValueError, match="positive integer"):
        service.answer_question("Test question", limit=limit)


def test_rag_service_resolves_follow_up_before_retrieval(
    retrieval_results,
):
    bm25 = FakeBM25Service(retrieval_results)
    llm = FakeLLMService()

    llm.resolved_question = "Which technologies does Orchid Relay use?"

    service = RAGService(bm25_service=bm25, llm_service=llm)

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

    service.answer_question(
        question="Which technologies does it use?",
        conversation_history=history,
    )

    assert bm25.last_query == (
        "Which technologies does Orchid Relay use?"
    )

    assert llm.last_question == (
        "Which technologies does Orchid Relay use?"
    )

    assert llm.last_history == history