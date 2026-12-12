from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from app.schemas.chat import ChatCitation, ChatResponse
from app.services.bm25_service import get_bm25_service
from app.services.llm_service import (
    GeminiLLMService,
    GeneratedAnswer,
)


class RAGService:
    """
    Coordinates document retrieval and LLM answer generation.
    """

    def __init__(
        self,
        bm25_service: Any | None = None,
        llm_service: Any | None = None,
    ) -> None:
        self.bm25_service = bm25_service or get_bm25_service()
        self.llm_service = llm_service or GeminiLLMService()

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if isinstance(value, bool):
            return None

        if isinstance(value, int):
            return value

        return None

    @staticmethod
    def _optional_str(value: Any) -> str | None:
        if isinstance(value, str) and value.strip():
            return value.strip()

        return None

    @classmethod
    def _prepare_contexts(
        cls,
        results: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, ChatCitation]]:
        """Convert BM25 results into LLM contexts and citation metadata."""
        contexts = []
        citation_lookup = {}

        for result in results:
            if not isinstance(result, Mapping):
                continue

            text = result.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            metadata = result.get("metadata") or {}

            if not isinstance(metadata, Mapping):
                metadata = {}

            source_id = f"S{len(contexts) + 1}"

            filename = (
                cls._optional_str(metadata.get("filename"))
                or "Unknown source"
            )

            page_number = cls._optional_int(metadata.get("page_number"))
            chunk_index = cls._optional_int(metadata.get("chunk_index"))

            document_id = cls._optional_str(metadata.get("document_id"))
            chunk_id = (
                cls._optional_str(result.get("chunk_id"))
                or cls._optional_str(metadata.get("chunk_id"))
            )

            contexts.append(
                {
                    "source_id": source_id,
                    "text": text.strip(),
                    "filename": filename,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                }
            )

            citation_lookup[source_id] = ChatCitation(
                source_id=source_id,
                filename=filename,
                page_number=page_number,
                chunk_index=chunk_index,
                document_id=document_id,
                chunk_id=chunk_id,
            )

        return contexts, citation_lookup

    def answer_question(
        self,
        question: str,
        limit: int = 5,
    ) -> ChatResponse:
        """Retrieve relevant chunks and generate a grounded answer."""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("Limit must be a positive integer.")

        # 1. Retrieve relevant chunks using BM25.
        retrieval_results = self.bm25_service.search(
            question.strip(),
            limit=limit,
        )

        if not isinstance(retrieval_results, list):
            raise RuntimeError("BM25 search must return a list of results.")

        # 2. Prepare contexts and preserve source metadata.
        contexts, citation_lookup = self._prepare_contexts(
            retrieval_results
        )

        # 3. Generate a grounded answer.
        generated: GeneratedAnswer = self.llm_service.generate_answer(
            question=question.strip(),
            contexts=contexts,
        )

        # 4. Resolve the LLM's source IDs into actual document citations.
        citations = [
            citation_lookup[source_id]
            for source_id in generated.citation_ids
            if source_id in citation_lookup
        ]

        return ChatResponse(
            answer=generated.answer,
            citations=citations,
            retrieved_count=len(contexts),
        )


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    """Return a shared RAG service instance."""
    return RAGService(
        bm25_service=get_bm25_service(),
        llm_service=GeminiLLMService(),
    )