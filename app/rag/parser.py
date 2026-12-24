"""Convert a PDF into Docling's structured JSON and readable Markdown."""

import json
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


def parse_pdf(source: Path, output_dir: Path) -> tuple[Path, Path, int, int]:
    """Convert a PDF and save its structured representation and Markdown."""
    pipeline_options = PdfPipelineOptions(do_ocr=False)
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        },
        show_progress=True,
    )
    result = converter.convert(source)
    document = result.document

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{source.stem}.docling.json"
    markdown_path = output_dir / f"{source.stem}.md"

    json_path.write_text(
        json.dumps(document.export_to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    markdown_path.write_text(document.export_to_markdown(), encoding="utf-8")

    page_count = len(document.pages)
    table_count = len(document.tables)
    return json_path, markdown_path, page_count, table_count
