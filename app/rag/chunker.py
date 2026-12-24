"""Create page-aware baseline chunks from Docling's structured JSON."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source_document: str
    page: int
    section: str


def _ordered_items(document: dict[str, Any]) -> Iterator[dict[str, Any]]:
    items = {
        item["self_ref"]: item
        for key in ("texts", "tables", "groups")
        for item in document.get(key, [])
    }
    visited: set[str] = set()

    def visit(ref: str) -> Iterator[dict[str, Any]]:
        if ref in visited or ref not in items:
            return
        visited.add(ref)
        item = items[ref]
        if ref.startswith("#/texts/") or ref.startswith("#/tables/"):
            yield item
            return
        for child in item.get("children", []):
            yield from visit(child["$ref"])

    for child in document["body"]["children"]:
        yield from visit(child["$ref"])


def _table_text(table: dict[str, Any]) -> str:
    cells = table.get("data", {}).get("table_cells", [])
    return "\n".join(cell["text"] for cell in cells if cell.get("text", "").strip())


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + size // 2:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return pieces


def chunk_document(
    source: Path,
    size: int,
    overlap: int,
) -> list[Chunk]:
    """Chunk ordered text and tables while keeping page and section metadata."""
    document = json.loads(source.read_text(encoding="utf-8"))
    document_name = document.get("origin", {}).get("filename", source.name)
    blocks: list[tuple[int, str, str]] = []
    current_section = ""
    current_page = 1

    for item in _ordered_items(document):
        label = item.get("label", "")
        text = item.get("text", "") if label != "table" else _table_text(item)
        if label in {"page_header", "page_footer"} or not text.strip():
            continue

        provenance = item.get("prov", [])
        if provenance:
            current_page = provenance[0]["page_no"]
        if label == "section_header":
            current_section = text.strip()
            continue

        blocks.append((current_page, current_section, text.strip()))

    chunks: list[Chunk] = []
    page_chunk_counts: dict[int, int] = {}
    current_key: tuple[int, str] | None = None
    current_text: list[str] = []

    def flush() -> None:
        if current_key is None:
            return
        page, section = current_key
        body = "\n\n".join(current_text)
        if section:
            body = f"{section}\n\n{body}"
        for part in _split_text(body, size, overlap):
            part_number = page_chunk_counts.get(page, 0) + 1
            page_chunk_counts[page] = part_number
            chunk_id = f"{source.stem}:p{page}:c{part_number}"
            chunks.append(Chunk(chunk_id, part, document_name, page, section))

    for page, section, text in blocks:
        key = (page, section)
        if key != current_key:
            flush()
            current_key = key
            current_text = []
        current_text.append(text)
    flush()
    return chunks


def chunks_as_dicts(chunks: list[Chunk]) -> list[dict[str, Any]]:
    return [asdict(chunk) for chunk in chunks]
