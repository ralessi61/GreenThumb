from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the Markdown knowledge base bundled with the project.
knowledge_base = Path(__file__).parents[1] / "data" / "kb"
docs = [
    Document(
        page_content=path.read_text(encoding="utf-8"),
        metadata={"topic": path.stem, "source": str(path)},
    )
    for path in knowledge_base.rglob("*.md")
]

# Chunking
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=80)
chunks = splitter.split_documents(docs)

# Indexing
vectorstore = Chroma.from_documents(
    documents=chunks, embedding=OpenAIEmbeddings(model="text-embedding-3-small")
)

print(f"✅ Knowledge base ready — {len(chunks)} chunks indexed in {len(vectorstore)} vectors.")


SCORE_THRESHOLD = 0.3


def retrieve_from_kb(query: str, k: int = 3) -> list[dict]:
    """Recupera i chunk più rilevanti dalla knowledge base."""
    # similarity_search_with_relevance_scores restituisce
    # direttamente la similarità (0-1) invece della distanza L2
    results = vectorstore.similarity_search_with_relevance_scores(query, k=k)

    filtered = [
        {
            "text": doc.page_content,
            "topic": doc.metadata.get("topic", ""),
            "similarity": score,
        }
        for doc, score in results
        if score >= SCORE_THRESHOLD
    ]

    print(
        f"  🔍 Retrieved: {len(filtered)}/{k} chunk "
        f"(scores: {[f'{s:.2f}' for _, s in results]})"
    )
    return filtered


def format_chunks(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[Topic: {c['topic']} | Similarity: {c['similarity']:.2f}]\n{c['text']}"
        for c in chunks
    )
