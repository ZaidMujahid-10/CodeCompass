from app.services.llm_service import GeminiLLMService


def main():
    llm = GeminiLLMService()

    contexts = [
        {
            "source_id": "S1",
            "text": (
                "The Developer Knowledge Assistant backend "
                "is built using Python and FastAPI."
            ),
            "filename": "project-notes.txt",
            "page_number": 1,
            "chunk_index": 0,
        }
    ]

    question = "Which technologies are used in the backend?"

    print("Sending request to Gemini...")

    result = llm.generate_answer(
        question=question,
        contexts=contexts,
    )

    print("\nGemini response:")
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()