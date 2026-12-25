"""Search the local dense ChromaDB index."""

import argparse
import sys

from app.config import load_settings
from app.rag.embeddings import create_embedding_provider
from app.rag.retriever import search


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Question to search for")
    args = parser.parse_args()
    settings = load_settings()

    try:
        provider = create_embedding_provider(
            settings.embedding_provider,
            settings.embedding_model,
            settings.timeout_seconds,
            settings.embedding_max_retries,
        )
        results = search(
            settings.chroma_path,
            settings.collection_name,
            provider,
            args.question,
            settings.top_k,
        )
    except Exception as exc:
        print(f"Search failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    for rank, result in enumerate(results, start=1):
        metadata = result["metadata"]
        print(
            f"[{rank}] {metadata['source_document']} | page {metadata['page']} | "
            f"{metadata['section']} | distance {result['distance']:.4f}"
        )
        print(result["text"])
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
