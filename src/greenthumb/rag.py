import os
import threading
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from greenthumb.logging_config import get_logger

load_dotenv()
logger = get_logger("rag")

# CodeReview: read threshold and embedding model from environment instead of hardcoding.
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.30"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# CodeReview: avoid indexing and calling OpenAI embeddings at module import-time.
# Use thread-safe lazy initialization via get_vectorstore() instead.
_vectorstore: Chroma | None = None
_vectorstore_lock = threading.Lock()


def get_vectorstore() -> Chroma:
    """Lazily load, chunk, and index the Markdown knowledge base into ChromaDB.

    Returns:
        Chroma: The initialized cosine-space ChromaDB vector store instance.
    """
    global _vectorstore  # CodeReview: lazy singleton cache avoids re-embedding on import
    if _vectorstore is not None:
        return _vectorstore

    with _vectorstore_lock:
        if _vectorstore is not None:
            return _vectorstore

        knowledge_base = Path(__file__).parents[1] / "data" / "kb"
        docs = [
            Document(
                page_content=path.read_text(encoding="utf-8"),
                metadata={
                    "topic": path.stem,
                    "source": path.relative_to(knowledge_base).as_posix(),
                },
            )
            for path in knowledge_base.rglob("*.md")
        ]

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
        chunks = splitter.split_documents(docs)

        _vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=OpenAIEmbeddings(model=EMBEDDING_MODEL),
            collection_metadata={"hnsw:space": "cosine"},
        )
        # CodeReview: use structured logger instead of print() side-effects at import-time.
        logger.info(
            "Knowledge base ready — %d chunks indexed in %d vectors.",
            len(chunks),
            _vectorstore._collection.count(),
        )
        return _vectorstore


def retrieve_from_kb(query: str, k: int = 5) -> list[dict]:
    """Retrieve the most relevant chunks from the knowledge base above SCORE_THRESHOLD.

    Args:
        query: Natural-language search query.
        k: Maximum number of candidate chunks to retrieve before threshold filtering.

    Returns:
        list[dict]: Filtered chunk dictionaries with text, topic, similarity, and source.
    """
    store = get_vectorstore()  # CodeReview: lazy access to vector store
    results = store.similarity_search_with_relevance_scores(query, k=k)
    filtered = [
        {
            "text": doc.page_content,
            "topic": doc.metadata.get("topic", ""),
            "similarity": score,
            "source": doc.metadata.get("source", ""),
        }
        for doc, score in results
        if score >= SCORE_THRESHOLD
    ]

    logger.debug(
        "Retrieved %d/%d chunks (scores: %s)",
        len(filtered),
        k,
        [f"{s:.2f}" for _, s in results],
    )
    return filtered


def format_chunks(chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable context string with source paths.

    Args:
        chunks: List of retrieved chunk dictionaries returned by retrieve_from_kb.

    Returns:
        str: Concatenated text blocks prefixed with source, topic, and similarity score.
    """
    return "\n\n".join(
        f"[Source: {c['source']} | Topic: {c['topic']} | Similarity: {c['similarity']:.2f}]\n{c['text']}"
        for c in chunks
    )
