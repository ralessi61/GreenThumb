from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
# Load the Markdown knowledge base bundled with the project.
knowledge_base = Path(__file__).parents[1] / "data" / "kb"
docs = [
    Document(
        page_content=path.read_text(encoding="utf-8"),
        metadata={
            "topic": path.stem,
            "source": path.relative_to(knowledge_base).as_posix(),
        },  # so we have "guides/bulbi_autunnali.md"
    )
    for path in knowledge_base.rglob("*.md")
]

# Chunking
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
chunks = splitter.split_documents(docs)

# Indexing
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
    collection_metadata={"hnsw:space": "cosine"},
)

print(
    f"Knowledge base ready — {len(chunks)} chunks indexed in {vectorstore._collection.count()} vectors."
)


SCORE_THRESHOLD = 0.3


def retrieve_from_kb(query: str, k: int = 3) -> list[dict]:
    """Retrieve the most relevant chunks from the knowledge base."""
    results = vectorstore.similarity_search_with_relevance_scores(query, k=k)
    # querying Chroma with k=4 vectordb gives back 4 chunk, with a score between 0 and 1, where 1 is the most similar.
    # We filter out chunks with a score below SCORE_THRESHOLD.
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

    print(
        f"  Retrieved: {len(filtered)}/{k} chunk "
        f"(scores: {[f'{s:.2f}' for _, s in results]})"
    )
    return filtered


def format_chunks(chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable context string with source paths."""
    return "\n\n".join(
        f"[Source: {c['source']} | Topic: {c['topic']} | Similarity: {c['similarity']:.2f}]\n{c['text']}"
        for c in chunks
    )
