
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi
from nltk.stem.snowball import SnowballStemmer


DEFAULT_PROCESSED_DIR = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "processed"
)

# fix the RAW TEXT before it is split.
TEXT_REPLACEMENTS = [
    (re.compile(r"\basp\s*\.?\s*net\b", re.IGNORECASE), "aspnet dotnet"),
    (re.compile(r"(?<![a-z0-9])\.net\b", re.IGNORECASE), "dotnet"),
    (
        re.compile(
            r"\b(node|react|express|next|vue)\.?\s*js\b",
            re.IGNORECASE,
        ),
        r"\1js",
    ),
]

# Decides what counts as a "word"
TOKEN_PATTERN = re.compile(
    r"c\+\+|c#|[a-z0-9]+",
    re.IGNORECASE,
)

# Negation words are intentionally excluded
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could", "did", "do", "does", "doing", "for", "from", "had", "has", "have", "having", "he", "her", "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our", "ours", "she", "so", "than", "that", "the", "their", "theirs", "them", "there", "these", "they", "this", "those", "then", "to", "too", "up", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your", "yours",
}

TOKEN_ALIASES = {
    # Irregular verbs
    "built": "build",
    "led": "lead",
    "wrote": "write",
    "ran": "run",

    # Common software abbreviations
    "js": "javascript",
    "ts": "typescript",
    "csharp": "c#",
    "cplusplus": "c++",
    "k8s": "kubernetes",
    "db": "database",
    "mongo": "mongodb",
    "postgres": "postgresql",
    "tech": "technology",
}

# Preserve technical names from English stemming.
PROTECTED_TECHNICAL_TERMS = {
    "aspnet",
    "dotnet",
    "javascript",
    "typescript",
    "java",
    "angular",
    "angularjs",
    "nodejs",
    "reactjs",
    "expressjs",
    "nextjs",
    "vuejs",
    "mysql",
    "mongodb",
    "postgresql",
    "elasticsearch",
    "aws",
    "athena",
    "mern",
    "tailwind",
    "docker",
    "rabbitmq",
    "qdrant",
    "fastapi",
    "python",
    "github",
    "git",
    "kubernetes",
    "rest",
    "api",
    "jwt",
    "sql",
    "html",
    "css",
    "bm25",
    "rag",
    "ragas",
    "llm",
}

STEMMER = SnowballStemmer("english")


def tokenize(text: str) -> list[str]:
    """Normalize text into searchable BM25 tokens."""

    for pattern, replacement in TEXT_REPLACEMENTS:
        text = pattern.sub(replacement, text)

    normalized_tokens = []

    for match in TOKEN_PATTERN.finditer(text):
        raw_token = match.group(0)
        token = raw_token.lower()

        is_it_acronym = raw_token == "IT"

        if token in STOPWORDS and not is_it_acronym:
            continue

        token = TOKEN_ALIASES.get(token, token)

        if token in PROTECTED_TECHNICAL_TERMS:
            normalized_tokens.append(token)
            continue

        if token.isalpha():
            token = STEMMER.stem(token)

        normalized_tokens.append(token)

    return normalized_tokens


class BM25Service:
    """
    Provides keyword-based document retrieval using BM25.
    """

    def __init__(self, documents: list[dict[str, Any]]):
        if not documents:
            raise ValueError("BM25 corpus cannot be empty")

        self.documents = []
        self.tokenized_corpus = []

        for index, document in enumerate(documents):
            text = document.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Invalid document text at index {index}"
                )

            tokens = tokenize(text)

            if not tokens:
                continue

            self.documents.append(document)
            self.tokenized_corpus.append(tokens)

        if not self.documents:
            raise ValueError("BM25 corpus contains no searchable text")

        self.index = BM25Okapi(self.tokenized_corpus)

    @classmethod
    def from_processed_directory(
        cls,
        processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    ) -> "BM25Service":
        """
        Load all processed JSONL chunks and build the BM25 index.
        """

        processed_dir = Path(processed_dir)

        if not processed_dir.exists():
            raise FileNotFoundError(
                f"Processed directory not found: {processed_dir}"
            )

        files = sorted(processed_dir.glob("*.jsonl"))

        if not files:
            raise ValueError("No processed JSONL files found")

        documents = []

        for file_path in files:
            with file_path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue

                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSON in {file_path.name}, "
                            f"line {line_number}"
                        ) from exc

                    if (
                        not isinstance(record, dict)
                        or not isinstance(record.get("metadata"), dict)
                    ):
                        raise ValueError(
                            f"Invalid chunk structure in "
                            f"{file_path.name}, line {line_number}"
                        )

                    documents.append(record)

        return cls(documents)

    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the most relevant chunks using BM25 scores.
        """

        if not isinstance(query, str) or not query.strip():
            return []

        if limit <= 0:
            raise ValueError("Search limit must be greater than zero")

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for index in ranked_indices:
            score = float(scores[index])

            # Ignore documents with no matching query terms.
            if score == 0:
                continue

            document = self.documents[index]

            results.append(
                {
                    "chunk_id": document["metadata"]["chunk_id"],
                    "text": document["text"],
                    "score": score,
                    "metadata": document["metadata"],
                }
            )

            if len(results) >= limit:
                break

        return results


@lru_cache(maxsize=1)
def get_bm25_service() -> BM25Service:
    """
    Build and cache the BM25 index for the processed documents.
    """
    return BM25Service.from_processed_directory()