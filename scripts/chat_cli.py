"""Ask the chatbot a question from the terminal and see exactly what it retrieved.

Use this to calibrate RETRIEVAL_MIN_SCORE: ask questions the documents DO answer and
questions they do NOT, and compare the top scores.

    cd api && source .venv/bin/activate
    python scripts/chat_cli.py "How do I restart the API service?"
    python scripts/chat_cli.py --retrieve-only "What is the leave policy?"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.modules.chatbot.main import get_runtime  # noqa: E402
from app.modules.chatbot.models.chat_models import ChatError, ChatRequest  # noqa: E402


def main() -> int:
    try:
        return run()
    finally:
        try:
            from app.modules.chatbot.main import get_runtime as _g
            _g().store.close()
        except Exception:
            pass


def run() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--retrieve-only", action="store_true", help="skip the LLM, only show retrieved chunks")
    args = ap.parse_args()

    rt = get_runtime()
    settings = rt.service.settings
    vector = rt.embedder.embed_query(args.question)
    hits = rt.store.search(vector, settings.retrieval_top_k, 0.0, None)  # threshold off: show everything
    print(f"threshold RETRIEVAL_MIN_SCORE = {settings.retrieval_min_score}  (hits below it are ignored by the chatbot)\n")
    if not hits:
        print("Nothing in the vector database. Publish a document first.")
        return 1
    for i, h in enumerate(hits, 1):
        p = h.payload
        mark = "USED   " if h.score >= settings.retrieval_min_score else "IGNORED"
        print(f"[{i}] {h.score:.3f} {mark} {' > '.join(p.get('heading_path') or []) or p.get('doc_title')}")
        print(f"     {(p.get('text') or '')[:160]!r}")
    if args.retrieve_only:
        return 0

    print("\n--- answer ---")
    for ev in rt.service.stream_answer(ChatRequest(question=args.question)):
        if ev["type"] == "token":
            print(ev["text"], end="", flush=True)
        elif ev["type"] == "error":
            print(f"\n[error] {ev['message']}")
            return 2
    print()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ChatError as exc:
        print(f"\nError: {exc}")
        if "already accessed" in str(exc):
            print("The API is running and holds the embedded Qdrant files. Stop it first (sudo systemctl stop workmind-api),")
            print("or run Qdrant as a server (QDRANT_URL=...) so both can connect at the same time.")
        raise SystemExit(2)
