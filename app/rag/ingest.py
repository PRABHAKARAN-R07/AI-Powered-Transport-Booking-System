"""Document loading, markdown-aware chunking, embedding, and ChromaDB ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable, List, Optional

import chromadb
from chromadb.utils import embedding_functions

from app.config import get_settings

COLLECTION_NAME = "transport_knowledge_base"


@dataclass
class DocumentChunk:
    """Represents a chunk of a company knowledge document."""

    chunk_id: str
    content: str
    source: str
    section: str
    chunk_index: int


def load_markdown_documents(documents_dir: Path) -> List[tuple[str, str]]:
    """Load all .md and .txt files from the documents directory."""
    if not documents_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {documents_dir}")

    docs: List[tuple[str, str]] = []
    for path in sorted(documents_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8").strip()
            if text:
                docs.append((path.name, text))
    return docs


def split_markdown_into_chunks(
    filename: str,
    text: str,
    max_chunk_chars: int = 900,
    overlap_chars: int = 120,
) -> List[DocumentChunk]:
    """Split markdown text by headings while preserving document & section context."""
    lines = text.splitlines()
    doc_title = filename
    for line in lines:
        if line.startswith("# "):
            doc_title = line[2:].strip()
            break

    sections: List[tuple[str, str]] = []
    current_heading = "Overview"
    current_lines: List[str] = []

    for line in lines:
        if re.match(r"^#{2,3}\s+", line):
            if current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append((current_heading, body))
            current_heading = re.sub(r"^#{2,3}\s+", "", line).strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_heading, body))

    chunks: List[DocumentChunk] = []
    chunk_idx = 0

    for section_title, section_body in sections:
        prefix = f"[Document: {doc_title} | File: {filename} | Section: {section_title}]\n"
        if len(prefix) + len(section_body) <= max_chunk_chars:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{filename}::chunk_{chunk_idx}",
                    content=f"{prefix}{section_body}",
                    source=filename,
                    section=section_title,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1
            continue

        # Split oversized sections at line boundaries with overlap
        body_lines = section_body.splitlines()
        buffer: List[str] = []
        buffer_len = 0
        body_limit = max(250, max_chunk_chars - len(prefix))

        for line in body_lines:
            line_len = len(line) + 1
            if buffer and buffer_len + line_len > body_limit:
                chunk_text = "\n".join(buffer).strip()
                if chunk_text:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{filename}::chunk_{chunk_idx}",
                            content=f"{prefix}{chunk_text}",
                            source=filename,
                            section=section_title,
                            chunk_index=chunk_idx,
                        )
                    )
                    chunk_idx += 1

                # Keep trailing lines up to overlap_chars
                overlap_buf: List[str] = []
                overlap_len = 0
                for prev_line in reversed(buffer):
                    if overlap_len + len(prev_line) + 1 > overlap_chars:
                        break
                    overlap_buf.insert(0, prev_line)
                    overlap_len += len(prev_line) + 1
                buffer = overlap_buf
                buffer_len = overlap_len

            buffer.append(line)
            buffer_len += line_len

        if buffer:
            chunk_text = "\n".join(buffer).strip()
            if chunk_text:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{filename}::chunk_{chunk_idx}",
                        content=f"{prefix}{chunk_text}",
                        source=filename,
                        section=section_title,
                        chunk_index=chunk_idx,
                    )
                )
                chunk_idx += 1

    return chunks


def get_embedding_function():
    """Return ChromaDB's local ONNX MiniLM-L6-v2 embedding function."""
    return embedding_functions.DefaultEmbeddingFunction()


def get_chroma_client(persist_dir: Optional[Path] = None) -> chromadb.ClientAPI:
    """Return a persistent ChromaDB client."""
    target_dir = persist_dir or get_settings().chroma_persist_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(target_dir))


def ingest_documents(
    documents_dir: Optional[Path] = None,
    persist_dir: Optional[Path] = None,
    collection_name: str = COLLECTION_NAME,
    embedding_fn=None,
    reset: bool = True,
) -> dict:
    """Load documents, chunk them, embed them, and store them in ChromaDB."""
    settings = get_settings()
    docs_path = documents_dir or settings.documents_dir
    chroma_path = persist_dir or settings.chroma_persist_dir
    embed_fn = embedding_fn or get_embedding_function()

    raw_docs = load_markdown_documents(docs_path)
    all_chunks: List[DocumentChunk] = []
    for filename, text in raw_docs:
        all_chunks.extend(split_markdown_into_chunks(filename, text))

    client = get_chroma_client(chroma_path)
    if reset:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    if all_chunks:
        collection.upsert(
            ids=[c.chunk_id for c in all_chunks],
            documents=[c.content for c in all_chunks],
            metadatas=[
                {
                    "source": c.source,
                    "section": c.section,
                    "chunk_index": c.chunk_index,
                }
                for c in all_chunks
            ],
        )

    return {
        "documents_loaded": len(raw_docs),
        "chunks_indexed": len(all_chunks),
        "collection_name": collection_name,
        "files": [name for name, _ in raw_docs],
    }
