"""Build or rebuild the local ChromaDB index from stored embeddings."""

import argparse
import sys

from app.config import load_settings
from app.rag.retriever import build_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="Clear the collection before indexing")
    args = parser.parse_args()
    settings = load_settings()
    if not settings.embedded_data.is_file():
        print(f"Embeddings file not found: {settings.embedded_data}", file=sys.stderr)
        return 1

    try:
        count = build_index(
            settings.embedded_data,
            settings.chroma_path,
            settings.collection_name,
            settings.embedding_provider,
            settings.embedding_model,
            reset=args.reset,
        )
    except Exception as exc:
        print(f"Index build failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Indexed {count} chunks in {settings.chroma_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
