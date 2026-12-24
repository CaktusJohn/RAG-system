"""Parse the configured Kia Rio 4 manual with Docling."""

import sys

from app.config import load_settings
from app.rag.parser import parse_pdf


def main() -> int:
    settings = load_settings()
    if not settings.document.is_file():
        print(f"PDF not found: {settings.document}", file=sys.stderr)
        return 1

    try:
        json_path, markdown_path, page_count, table_count = parse_pdf(
            settings.document,
            settings.parsed_data,
        )
    except Exception as exc:
        print(f"Docling conversion failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"Parsed {settings.document.name}: {page_count} pages, {table_count} tables")
    print(f"Structured JSON: {json_path}")
    print(f"Readable Markdown: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
