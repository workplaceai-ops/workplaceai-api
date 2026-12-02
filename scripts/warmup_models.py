"""Download the Docling and Marker model weights by running both on a tiny sample PDF.

Run once after installing (as the SAME user that runs the API, because the weights go
into that user's ~/.cache):

    cd api && source .venv/bin/activate && python scripts/warmup_models.py

Needs outbound HTTPS to Hugging Face (Docling) and models.datalab.to (Marker). It exits
non-zero if either parser fails, so it can be used in a deploy script.
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sample_pdf(path: Path) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 90), "Warm-up document", fontsize=22, fontname="hebo")
    page.insert_text((72, 130), "1. Section", fontsize=15, fontname="hebo")
    page.insert_text((72, 160), "Some body text for the models to read.", fontsize=11)
    doc.save(str(path))


def main() -> int:
    from app.modules.document_processing.parsers.parser_1 import DoclingParser
    from app.modules.document_processing.parsers.parser_2 import MarkerParser

    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "warmup.pdf"
        sample_pdf(pdf)
        steps = [
            ("Docling", lambda: DoclingParser._get_converter().convert(str(pdf))),
            ("Marker", lambda: MarkerParser._get_converter()(str(pdf))),
        ]
        for name, run in steps:
            started = time.time()
            print(f"[{name}] loading models (the first run downloads them)...", flush=True)
            try:
                run()
                print(f"[{name}] OK in {time.time() - started:.0f}s")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"[{name}] FAILED: {type(exc).__name__}: {str(exc)[:300]}")
    if failures:
        print("\nSome models could not be downloaded. Check outbound access to huggingface.co and models.datalab.to,")
        print("or copy the caches from a machine that has them (see the README, 'Offline server').")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
