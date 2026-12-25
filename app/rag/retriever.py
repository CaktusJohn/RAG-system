"""Persistent ChromaDB index and dense retrieval operations."""

import json
from pathlib import Path
from typing import Any

import chromadb

from app.rag.embeddings import EmbeddingProvider


def build_index(
    embeddings_file: Path,
    db_path: Path,
    collection_name: str,
    embedding_provider: str,
    embedding_model: str,
    reset: bool = False,
) -> int:
    """Store precomputed embeddings and metadata in a persistent collection."""
    data = json.loads(embeddings_file.read_text(encoding="utf-8"))
    if data["embedding_provider"] != embedding_provider or data["embedding_model"] != embedding_model:
        raise ValueError("Embedding file does not match the configured provider and model")

    collection = chromadb.PersistentClient(path=str(db_path)).get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )
    if reset:
        existing_ids = collection.get()["ids"]
        if existing_ids:
            collection.delete(ids=existing_ids)

    chunks = data["chunks"]
    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=[chunk["embedding"] for chunk in chunks],
        metadatas=[
            {
                "source_document": chunk["source_document"],
                "page": chunk["page"],
                "section": chunk["section"],
            }
            for chunk in chunks
        ],
    )
    return collection.count()


def search(
    db_path: Path,
    collection_name: str,
    provider: EmbeddingProvider,
    question: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """Return the nearest chunks for a question embedding."""
    collection = chromadb.PersistentClient(path=str(db_path)).get_collection(
        name=collection_name,
        embedding_function=None,
    )
    query_embedding = provider.embed([question])[0]
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "id": chunk_id,
            "text": text,
            "metadata": metadata,
            "distance": distance,
        }
        for chunk_id, text, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        )
    ]
