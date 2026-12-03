
import pytest

from app.services.bm25_service import BM25Service, tokenize



def test_tokenize_preserves_technology_names():
    result = tokenize(".NET, C#, C++, ASP.NET and Node.js")

    assert result == [
        ".net",
        "c#",
        "c++",
        "asp.net",
        "and",
        "node.js",
    ]


def test_bm25_ranks_matching_document_higher():
    documents = [
        {
            "text": "I developed backend APIs using .NET and Angular at Zeus Learning.",
            "metadata": {
                "chunk_id": "chunk-1",
                "filename": "resume.pdf",
            },
        },
        {
            "text": "I enjoy playing football and swimming.",
            "metadata": {
                "chunk_id": "chunk-2",
                "filename": "hobbies.txt",
            },
        },
        {
            "text": "I worked with Elasticsearch and AWS Athena for reporting.",
            "metadata": {
                "chunk_id": "chunk-3",
                "filename": "experience.txt",
            },
        },
    ]

    service = BM25Service(documents)

    results = service.search(
        "Zeus Learning .NET Angular",
        limit=3,
    )

    assert len(results) >= 1
    assert results[0]["chunk_id"] == "chunk-1"


def test_bm25_returns_empty_for_unmatched_query():
    documents = [
        {
            "text": "I develop backend APIs using .NET.",
            "metadata": {"chunk_id": "chunk-1"},
        },
        {
            "text": "I enjoy playing football.",
            "metadata": {"chunk_id": "chunk-2"},
        },
    ]

    service = BM25Service(documents)

    results = service.search("quantum physics")

    assert results == []


def test_invalid_limit_raises_error():
    documents = [
        {
            "text": "Sample document content.",
            "metadata": {"chunk_id": "chunk-1"},
        }
    ]

    service = BM25Service(documents)

    with pytest.raises(ValueError):
        service.search("sample", limit=0)