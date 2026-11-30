from pathlib import Path

def extract_with_docling(path: str) -> tuple[dict, str]:
    """Convert a source file into Docling's structured JSON plus Markdown preview."""
    try:
        from docling.document_converter import DocumentConverter
    except ImportError as exc:
        raise RuntimeError('Docling is not installed. Install requirements.txt to enable document extraction.') from exc
    result = DocumentConverter().convert(path)
    doc = result.document
    markdown = doc.export_to_markdown()
    # export_to_dict preserves document structure (pages, text, tables, layout items).
    structured = doc.export_to_dict()
    payload = {
        'schema_version': '1.0',
        'source': Path(path).name,
        'title': Path(path).stem,
        'markdown': markdown,
        'docling': structured,
    }
    return payload, markdown
