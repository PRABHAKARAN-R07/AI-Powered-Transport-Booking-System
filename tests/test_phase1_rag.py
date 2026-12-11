"""Phase 1 tests: document loading, chunking, ChromaDB ingestion, retrieval, and FastAPI RAG endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import List

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from fastapi.testclient import TestClient

from app.main import create_app
from app.rag.ingest import (
    load_markdown_documents,
    split_markdown_into_chunks,
    ingest_documents,
)
from app.rag.qa import KnowledgeRetriever, RAGService


class DeterministicHashEmbedding(EmbeddingFunction):
    """Offline-safe deterministic embedding function for fast unit tests."""

    def __call__(self, input: Documents) -> Embeddings:
        vectors: List[List[float]] = []
        vocab = [
            "rate", "km", "45", "minimum", "charge", "10-ton", "truck",
            "tata", "ace", "eicher", "taurus", "trailer", "capacity", "tons",
            "chennai", "coimbatore", "madurai", "trichy", "salem", "kanpur",
            "loading", "unloading", "toll", "waiting", "detention",
            "restricted", "prohibited", "explosives", "animals", "garments",
        ]
        for text in input:
            lower = text.lower()
            vec = [float(lower.count(word)) for word in vocab]
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeGroundedLLM:
    """Mock LLM that verifies retrieved context was injected and answers from it."""

    def __init__(self) -> None:
        self.calls: List[str] = []

    def invoke(self, messages):
        prompt_text = messages[-1].content
        self.calls.append(prompt_text)
        if "chocolate" in prompt_text.lower() or "moon" in prompt_text.lower():
            return FakeResponse(
                "I don't have that exact detail in our company documents right now, "
                "so our team will confirm this for you."
            )
        if "45" in prompt_text and "10-ton" in prompt_text.lower():
            return FakeResponse(
                "Based on our pricing document, the fictional sample rate for a 10-Ton Truck "
                "(Closed Container) is Rs 45 per km with a minimum charge of Rs 4,500. "
                "This is an approximate sample rate; our team will confirm the final price."
            )
        return FakeResponse("Answered from retrieved company documents. Our team will confirm final details.")


def test_documents_exist_and_marked_fictional():
    docs_dir = Path(__file__).resolve().parent.parent / "documents"
    docs = load_markdown_documents(docs_dir)
    filenames = {name for name, _ in docs}
    assert {"pricing.md", "vehicle_capacity.md", "service_locations.md", "policies.md"}.issubset(filenames)
    for name, content in docs:
        assert "fictional" in content.lower(), f"{name} must mark sample values as fictional"


def test_markdown_chunking_preserves_context():
    docs_dir = Path(__file__).resolve().parent.parent / "documents"
    docs = dict(load_markdown_documents(docs_dir))
    chunks = split_markdown_into_chunks("pricing.md", docs["pricing.md"])
    assert len(chunks) >= 2
    assert any("Rs 45" in c.content or "| 45 |" in c.content for c in chunks)
    assert all(c.source == "pricing.md" for c in chunks)


def test_ingest_and_retrieve_with_chromadb(tmp_path: Path):
    docs_dir = Path(__file__).resolve().parent.parent / "documents"
    chroma_dir = tmp_path / "chroma_test"
    embed_fn = DeterministicHashEmbedding()

    summary = ingest_documents(
        documents_dir=docs_dir,
        persist_dir=chroma_dir,
        collection_name="test_phase1",
        embedding_fn=embed_fn,
        reset=True,
    )
    assert summary["documents_loaded"] == 4
    assert summary["chunks_indexed"] > 4

    retriever = KnowledgeRetriever(
        persist_dir=chroma_dir,
        documents_dir=docs_dir,
        collection_name="test_phase1",
        embedding_fn=embed_fn,
    )
    hits = retriever.retrieve("What is the rate per km for 10-Ton Truck?", top_k=3)
    assert len(hits) == 3
    assert any(h["source"] == "pricing.md" for h in hits)


def test_rag_service_and_fastapi_endpoints(tmp_path: Path):
    docs_dir = Path(__file__).resolve().parent.parent / "documents"
    chroma_dir = tmp_path / "chroma_api_test"
    embed_fn = DeterministicHashEmbedding()

    ingest_documents(
        documents_dir=docs_dir,
        persist_dir=chroma_dir,
        collection_name="test_phase1_api",
        embedding_fn=embed_fn,
        reset=True,
    )
    retriever = KnowledgeRetriever(
        persist_dir=chroma_dir,
        documents_dir=docs_dir,
        collection_name="test_phase1_api",
        embedding_fn=embed_fn,
    )
    fake_llm = FakeGroundedLLM()
    rag_service = RAGService(retriever=retriever, llm=fake_llm)
    app = create_app(rag_service=rag_service)
    client = TestClient(app)

    # Chat UI page loads
    page_res = client.get("/")
    assert page_res.status_code == 200
    assert "SRK Transport" in page_res.text

    # Health endpoint works
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"
    assert health_res.json()["rag"]["chunk_count"] > 0

    # Grounded question answered using retrieved documents
    chat_res = client.post("/api/chat", json={"message": "What is the rate per km for a 10-Ton Truck?"})
    assert chat_res.status_code == 200
    body = chat_res.json()
    assert "45" in body["answer"]
    assert len(body["sources"]) > 0
    assert len(fake_llm.calls) == 1

    # Out-of-document question triggers team confirmation fallback
    unknown_res = client.post("/api/chat", json={"message": "Do you deliver chocolate to the moon?"})
    assert unknown_res.status_code == 200
    assert "team will confirm" in unknown_res.json()["answer"].lower()
