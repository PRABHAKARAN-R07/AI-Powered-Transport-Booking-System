"""Retriever and LangGraph-based grounded RAG QA chain using Groq."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.rag.ingest import (
    COLLECTION_NAME,
    get_chroma_client,
    get_embedding_function,
    ingest_documents,
)

RAG_SYSTEM_PROMPT = """You are the customer support assistant for SRK Transport, a goods transport company in Tamil Nadu, India.

STRICT GROUNDING RULES:
1. Answer ONLY using the facts present in the RETRIEVED COMPANY DOCUMENTS below.
2. Do NOT invent, guess, or extrapolate rates, vehicle capacities, distances, cities, or policies that are not explicitly written in the retrieved documents.
3. If the retrieved documents do not contain enough information to answer the question, respond politely and clearly state: "I don't have that exact detail in our company documents right now, so our team will confirm this for you."
4. Whenever you mention prices or rates, remind the customer that sample rates are approximate and that our operations team will confirm the final price and availability.
5. Keep your answer clear, concise, and helpful in Indian English."""


class RAGState(TypedDict):
    """State passed through the Phase 1 LangGraph RAG workflow."""

    question: str
    top_k: int
    retrieved_docs: List[Dict[str, Any]]
    answer: str


class KnowledgeRetriever:
    """ChromaDB retriever that ensures documents are ingested before querying."""

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        documents_dir: Optional[Path] = None,
        collection_name: str = COLLECTION_NAME,
        embedding_fn=None,
    ) -> None:
        settings = get_settings()
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.documents_dir = documents_dir or settings.documents_dir
        self.collection_name = collection_name
        self.embedding_fn = embedding_fn or get_embedding_function()
        self._client = get_chroma_client(self.persist_dir)

    def _get_or_init_collection(self):
        collection = self._client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        if collection.count() == 0 and self.documents_dir.exists():
            ingest_documents(
                documents_dir=self.documents_dir,
                persist_dir=self.persist_dir,
                collection_name=self.collection_name,
                embedding_fn=self.embedding_fn,
                reset=False,
            )
            collection = self._client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self.embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
        return collection

    def retrieve(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Retrieve the top-k relevant document chunks for a user query."""
        collection = self._get_or_init_collection()
        count = collection.count()
        if count == 0:
            return []

        n_results = min(top_k, count)
        result = collection.query(
            query_texts=[query],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        items: List[Dict[str, Any]] = []
        for doc, meta, dist in zip(docs, metas, distances):
            items.append(
                {
                    "content": doc,
                    "source": (meta or {}).get("source", "unknown"),
                    "section": (meta or {}).get("section", "Overview"),
                    "distance": float(dist) if dist is not None else 0.0,
                }
            )
        return items

    def stats(self) -> Dict[str, Any]:
        """Return collection statistics."""
        collection = self._get_or_init_collection()
        return {
            "collection_name": self.collection_name,
            "chunk_count": collection.count(),
        }


def build_rag_graph(retriever: KnowledgeRetriever, llm: Optional[Any] = None):
    """Build a LangGraph StateGraph for grounded RAG question answering."""

    def _get_llm():
        if llm is not None:
            return llm
        settings = get_settings()
        if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY in your .env file."
            )
        return ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0.0,
        )

    def retrieve_node(state: RAGState) -> Dict[str, Any]:
        docs = retriever.retrieve(state["question"], top_k=state.get("top_k", 4))
        return {"retrieved_docs": docs}

    def generate_node(state: RAGState) -> Dict[str, Any]:
        docs = state.get("retrieved_docs", [])
        if not docs:
            return {
                "answer": (
                    "I don't have that exact detail in our company documents right now, "
                    "so our team will confirm this for you."
                )
            }

        context_blocks = []
        for idx, item in enumerate(docs, start=1):
            context_blocks.append(
                f"--- Excerpt {idx} (Source: {item['source']} | Section: {item['section']}) ---\n"
                f"{item['content']}"
            )
        context_text = "\n\n".join(context_blocks)

        user_prompt = (
            f"RETRIEVED COMPANY DOCUMENTS:\n{context_text}\n\n"
            f"CUSTOMER QUESTION:\n{state['question']}\n\n"
            "Remember: Use ONLY the retrieved documents above. If the answer is missing, "
            "say our team will confirm."
        )

        active_llm = _get_llm()
        response = active_llm.invoke(
            [
                SystemMessage(content=RAG_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        answer_text = response.content if hasattr(response, "content") else str(response)
        return {"answer": answer_text.strip()}

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


class RAGService:
    """High-level service wrapper for Phase 1 RAG Q&A."""

    def __init__(
        self,
        retriever: Optional[KnowledgeRetriever] = None,
        llm: Optional[Any] = None,
    ) -> None:
        self.retriever = retriever or KnowledgeRetriever()
        self.llm = llm
        self._graph = build_rag_graph(self.retriever, llm=self.llm)

    def ask(self, question: str, top_k: int = 4) -> Dict[str, Any]:
        """Run the RAG LangGraph and return the answer with retrieved sources."""
        result = self._graph.invoke(
            {
                "question": question,
                "top_k": top_k,
                "retrieved_docs": [],
                "answer": "",
            }
        )
        sources = [
            {
                "source": doc["source"],
                "section": doc["section"],
                "distance": round(doc["distance"], 4),
            }
            for doc in result.get("retrieved_docs", [])
        ]
        return {
            "question": question,
            "answer": result.get("answer", ""),
            "sources": sources,
            "retrieved_docs": result.get("retrieved_docs", []),
        }
