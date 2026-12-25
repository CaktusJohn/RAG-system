"""Create page-aware chunks and save their Mistral embeddings."""

import json
import sys

from app.config import load_settings
from app.rag.chunker import chunk_document, chunks_as_dicts
from app.rag.embeddings import create_embedding_provider


def main() -> int:
    settings = load_settings()
    parsed_file = settings.parsed_data / f"{settings.document.stem}.docling.json"
    if not parsed_file.is_file():
        print(f"Parsed Docling JSON not found: {parsed_file}", file=sys.stderr)
        return 1

    try:
        chunks = chunk_document(parsed_file, settings.chunk_size, settings.chunk_overlap)
        chunk_records = chunks_as_dicts(chunks)
        provider = create_embedding_provider(
            settings.embedding_provider,
            settings.embedding_model,
            settings.timeout_seconds,
            settings.embedding_max_retries,
        )
        partial_path = settings.embedded_data.with_suffix(".partial.jsonl")
        vectors: list[list[float]] = []
        completed = 0
        if partial_path.exists():
            with partial_path.open(encoding="utf-8") as partial_file:
                header = json.loads(next(partial_file))
                expected_header = {
                    "embedding_provider": settings.embedding_provider,
                    "embedding_model": settings.embedding_model,
                }
                if header != expected_header:
                    raise ValueError(f"Partial embeddings use different settings: {partial_path}")
                for line in partial_file:
                    record = json.loads(line)
                    if completed >= len(chunks) or record["id"] != chunks[completed].id or record["text"] != chunks[completed].text:
                        raise ValueError(f"Partial embeddings do not match current chunks: {partial_path}")
                    vectors.append(record["embedding"])
                    completed += 1
            print(f"Resuming after {completed}/{len(chunks)} chunks")

        settings.embedded_data.parent.mkdir(parents=True, exist_ok=True)
        file_mode = "a" if partial_path.exists() else "w"
        with partial_path.open(file_mode, encoding="utf-8") as partial_file:
            if file_mode == "w":
                json.dump(
                    {
                        "embedding_provider": settings.embedding_provider,
                        "embedding_model": settings.embedding_model,
                    },
                    partial_file,
                )
                partial_file.write("\n")
            for start in range(completed, len(chunks), settings.embedding_batch_size):
                batch = chunks[start : start + settings.embedding_batch_size]
                batch_records = chunk_records[start : start + settings.embedding_batch_size]
                batch_vectors = provider.embed([chunk.text for chunk in batch])
                for record, vector in zip(batch_records, batch_vectors, strict=True):
                    json.dump({**record, "embedding": vector}, partial_file, ensure_ascii=False)
                    partial_file.write("\n")
                partial_file.flush()
                vectors.extend(batch_vectors)
                print(f"Embedded {len(vectors)}/{len(chunks)} chunks", flush=True)

        if len(vectors) != len(chunks):
            raise RuntimeError("The embedding count does not match the chunk count")
        output = {
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
            "dimensions": len(vectors[0]),
            "chunks": [
                {**chunk, "embedding": vector}
                for chunk, vector in zip(chunk_records, vectors, strict=True)
            ],
        }
        settings.embedded_data.write_text(
            json.dumps(output, ensure_ascii=False),
            encoding="utf-8",
        )
        partial_path.unlink()
    except Exception as exc:
        print(f"Chunking or embeddings failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"Created {len(chunks)} chunks with {len(vectors[0])}-dimensional embeddings")
    print(f"Saved: {settings.embedded_data}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
