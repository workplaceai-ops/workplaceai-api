import os
import tempfile

# Must be set before the app modules are imported (settings are read at import time).
os.environ["STORAGE_DIR"] = tempfile.mkdtemp(prefix="workmind-test-")
os.environ["RETRY_BACKOFF_SECONDS"] = "0"
os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:9"  # nothing listens here -> "Ollama down"


def make_pdf(path_or_none=None) -> bytes:
    """A small 4-page PDF with real font-size headings, a running header and page numbers."""
    import pymupdf

    doc = pymupdf.open()
    pages = [
        [("h1", "Employee Handbook"), ("p", "Welcome to Acme Corp."), ("h2", "1. Working Hours"),
         ("p", "Standard hours are 9:00 to 17:30."), ("p", "Core hours are 10:00 to 16:00.")],
        [("h2", "2. Leave Policy"), ("p", "Full-time employees receive 24 days of paid annual leave."),
         ("p", "Unused leave may be carried over, up to 5 days.")],
        [("h2", "3. Code of Conduct"), ("p", "Treat colleagues with respect at all times.")],
        [("h2", "4. Contacts"), ("p", "HR can be reached at hr@acme.example.")],
    ]
    for n, items in enumerate(pages, 1):
        page = doc.new_page()
        page.insert_text((72, 30), "ACME CONFIDENTIAL", fontsize=9)
        page.insert_text((280, 820), f"Page {n}", fontsize=9)
        y = 90
        for kind, text in items:
            if kind == "h1":
                page.insert_text((72, y), text, fontsize=22, fontname="hebo"); y += 36
            elif kind == "h2":
                page.insert_text((72, y), text, fontsize=15, fontname="hebo"); y += 28
            else:
                page.insert_text((72, y), text, fontsize=11); y += 18
    data = doc.tobytes()
    doc.close()
    return data
