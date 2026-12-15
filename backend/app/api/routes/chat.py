import logging

from fastapi import APIRouter, HTTPException, status

from app.schemas.chat import ChatRequest, ChatResponse
from app.services.llm_service import GeminiGenerationError
from app.services.rag_service import get_rag_service


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post(
    "/ask",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
)
def ask_question(request: ChatRequest) -> ChatResponse:
    """
    Accept a question, retrieve relevant document chunks,
    generate an answer, and return source citations.
    """
    try:
        rag_service = get_rag_service()

        return rag_service.answer_question(
            question=request.question,
            limit=request.limit,
            conversation_history=[
                message.model_dump()
                for message in request.conversation_history
            ],
        )

    except GeminiGenerationError as exc:
        logger.exception("Gemini answer generation failed.")

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Answer generation failed. Check the Gemini configuration and backend logs.",
        ) from exc

    except Exception as exc:
        logger.exception("RAG request failed.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to process the question. Check the backend logs.",
        ) from exc