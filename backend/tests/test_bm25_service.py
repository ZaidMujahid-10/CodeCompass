
import pytest

from app.services.bm25_service import BM25Service, tokenize



def test_tokenize_preserves_technology_names():
    result = tokenize(".NET, C#, C++, ASP.NET and Node.js")

    assert result == [
        "dotnet",
        "c#",
        "c++",
        "aspnet",
        "dotnet",
        "nodejs",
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


def test_stemming_normalizes_grammatical_variations():
    result = tokenize(
        "develop developed developing "
        "build built building builds "
        "use used using "
        "technology technologies"
    )

    assert result == [
        "develop", "develop", "develop",
        "build", "build", "build", "build",
        "use", "use", "use",
        "technolog", "technolog",
    ]


def test_domain_aliases_normalize_technical_variations():
    result = tokenize(
        "JS TS dotnet ASPNET NodeJS ReactJS "
        "CSharp Cplusplus DB tech"
    )

    assert result == [
        "javascript",
        "typescript",
        "dotnet",
        "aspnet",
        "dotnet",
        "nodejs",
        "reactjs",
        "c#",
        "c++",
        "databas",
        "technolog",
    ]


def test_technical_terms_are_protected_from_stemming():
    result = tokenize(
        "Java JavaScript Angular AngularJS AWS "
        "Elasticsearch Node.js .NET C# C++"
    )

    assert result == [
        "java",
        "javascript",
        "angular",
        "angularjs",
        "aws",
        "elasticsearch",
        "nodejs",
        "dotnet",
        "c#",
        "c++",
    ]


def test_stopwords_removed_but_negation_preserved():
    result = tokenize(
        "I did not build the application without authentication."
    )

    assert "i" not in result
    assert "did" not in result
    assert "the" not in result

    assert "not" in result
    assert "without" in result


def test_javascript_framework_variants_normalize_identically():
    assert tokenize("Node.js") == tokenize("nodejs")
    assert tokenize("Node JS") == tokenize("node.js")

    assert tokenize("React.js") == tokenize("reactjs")
    assert tokenize("Express.js") == tokenize("expressjs")

    assert tokenize("Next.js") == tokenize("nextjs")
    assert tokenize("Vue.js") == tokenize("vuejs")


def test_dotnet_variants_normalize_consistently():
    assert tokenize(".NET") == ["dotnet"]
    assert tokenize("dotnet") == ["dotnet"]

    assert tokenize("ASP.NET") == ["aspnet", "dotnet"]

    assert tokenize("ASP.NET Core") == [
        "aspnet",
        "dotnet",
        "core",
    ]


def test_distinct_framework_names_remain_distinct():
    assert tokenize("Java") != tokenize("JavaScript")
    assert tokenize("Angular") != tokenize("AngularJS")
    assert tokenize("React") != tokenize("React.js")
    assert tokenize("Next") != tokenize("Next.js")


def test_uppercase_it_is_preserved():
    assert "it" in tokenize("Information Technology IT")
    assert "it" not in tokenize("I built it using Python.")