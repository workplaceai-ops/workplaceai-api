"""Download the Docling and Marker model weights once, so the first real document is fast
(and so you can copy the caches to an offline server).

    cd api && source .venv/bin/activate && python scripts/warm_models.py

Needs internet access (Hugging Face). Safe to run again: already-downloaded files are reused.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_sample_pdf(path: Path) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 90), "Warm-up document", fontsize=22, fontname="hebo")
    page.insert_text((72, 130), "1. Section", fontsize=15, fontname="hebo")
    page.insert_text((72, 160), "Some body text so the layout models have something to read.", fontsize=11)
    doc.save(str(path))


def main() -> int:
    from app.modules.document_processing.parsers.parser_1 import DoclingParser
    from app.modules.document_processing.parsers.parser_2 import MarkerParser

    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "warmup.pdf"
        make_sample_pdf(pdf)

        print("Docling: downloading models and converting a sample PDF ...", flush=True)
        try:
            DoclingParser._get_converter().convert(str(pdf))
            print("  ok  (cache: ~/.cache/docling and ~/.cache/huggingface)")
        except Exception as exc:  # noqa: BLE001
            failed.append("Docling")
            print(f"  FAILED: {type(exc).__name__}: {str(exc)[:300]}")

        print("Marker: downloading models and converting a sample PDF ...", flush=True)
        try:
            MarkerParser._get_converter()(str(pdf))
            print("  ok  (cache: ~/.cache/datalab and ~/.cache/huggingface)")
        except Exception as exc:  # noqa: BLE001
            failed.append("Marker")
            print(f"  FAILED: {type(exc).__name__}: {str(exc)[:300]}")

    if failed:
        print(f"\nFailed: {', '.join(failed)}. Check outbound access to huggingface.co (and cdn-lfs.huggingface.co).")
        return 1
    print("\nAll models are cached.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
