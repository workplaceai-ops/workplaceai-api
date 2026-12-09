"""Phase 2 tests: real chunker, real Qdrant (embedded), real status files and HTTP routes.
Only Ollama (BGE-M3 embeddings and the Qwen3 reply) is replaced by fakes."""
import hashlib
import json
import math
import re

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.modules.chatbot import main as chatbot
from app.modules.chatbot.chat_service import ChatService, ThinkFilter
from app.modules.chatbot.chunker import DocumentChunker, chunk_uuid, split_text
from app.modules.chatbot.main import ChatRuntime
from app.modules.chatbot.models.chat_models import (
    NO_ANSWER_TEXT,
    ChatRequest,
    ChatSettings,
    ChatTurn,
    VectorStoreError,
)
from app.modules.chatbot.retriever import Retriever
from app.modules.chatbot.vector_store import QdrantStore
from app.modules.document_processing import main as pipeline
from app.modules.document_processing import pipeline_controller as pc
from app.modules.document_processing.models.processing_models import UserInfo
from app.modules.document_processing.parsers.parser_3 import PyMuPDFParser
from app.modules.document_processing.services import file_service
from app.modules.document_processing.services.ollama_service import OllamaError, OllamaService, OllamaUnavailableError
from tests.conftest import make_pdf
from tests.test_pipeline import FakeOllama, FakeParser

DIM = 256
STOP = {"the", "a", "an", "of", "to", "is", "are", "and", "in", "for", "how", "many", "do", "i", "my", "what", "per", "on", "at", "can", "we", "you"}


# ------------------------------------------------------------------------------ fakes
class FakeEmbedder:
    """Deterministic bag-of-words vectors: texts that share words are close. Stands in for BGE-M3."""

    model = "fake-bge-m3"

    @staticmethod
    def _vec(text: str) -> list[float]:
        v = [0.0] * DIM
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            if w not in STOP:
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class BrokenEmbedder(FakeEmbedder):
    def embed_documents(self, texts):
        raise OllamaError("Embedding model 'bge-m3' was not found in Ollama. Run: ollama pull bge-m3")


class FakeLLM:
    def __init__(self, pieces=None, error=None):
        self.pieces = pieces if pieces is not None else ["Employees get ", "24 days [1]."]
        self.error = error
        self.calls = []

    def chat_stream(self, model, messages, *, temperature=0.2, num_ctx=None, think=False):
        self.calls.append({"model": model, "messages": messages, "think": think, "num_ctx": num_ctx})
        if self.error:
            raise self.error
        yield from self.pieces


def make_settings(**overrides) -> ChatSettings:
    s = ChatSettings()
    s.qdrant_url, s.qdrant_path, s.qdrant_collection = "", ":memory:", "test_chunks"
    s.retrieval_min_score, s.chat_model = 0.2, "qwen3:4b"
    for k, v in overrides.items():
        setattr(s, k, v)
    return s


def make_runtime(embedder=None, llm=None, settings=None) -> ChatRuntime:
    settings = settings or make_settings()
    embedder = embedder or FakeEmbedder()
    store = QdrantStore(settings)
    return ChatRuntime(
        embedder=embedder,
        store=store,
        chunker=DocumentChunker(),
        service=ChatService(Retriever(embedder, store, settings), llm or FakeLLM(), settings),
    )


HANDBOOK = {
    "document_title": "Employee Handbook",
    "document_type": "Employee Handbook",
    "sections": [
        {"id": "s1", "title": "Employee Handbook", "level": 1, "content": "Welcome to Acme Corp.", "page_start": 1, "page_end": 1},
        {"id": "s2", "title": "1. Working Hours", "level": 2, "content": "", "page_start": 1, "page_end": 1},
        {"id": "s3", "title": "1.1 Core hours", "level": 3, "content": "Core hours are 10:00 to 16:00, Monday to Friday.", "page_start": 1, "page_end": 1},
        {"id": "s4", "title": "2. Leave Policy", "level": 2, "content": "Full-time employees receive 24 days of paid annual leave per year.\n\nUnused leave may be carried over, up to 5 days.", "page_start": 2, "page_end": 3},
        {"id": "s5", "title": "3. Expenses", "level": 2, "content": "Submit travel expense claims within 30 days using the finance portal.", "page_start": 3, "page_end": 3},
    ],
}


@pytest.fixture(autouse=True)
def clean_storage():
    """Every test starts with no documents (the storage folder is shared by the whole test session)."""
    for child in file_service.root_dir().glob("*"):
        if child.is_dir():
            import shutil

            shutil.rmtree(child, ignore_errors=True)
    yield


@pytest.fixture()
def rt():
    runtime = make_runtime()
    chatbot.set_runtime(runtime)
    yield runtime
    chatbot.set_runtime(None)


def published_doc(name="Handbook.pdf", final=None) -> str:
    """A finished document (final JSON written, status completed) ready to publish."""
    doc_id = pipeline.submit_document(name, make_pdf(), UserInfo(document_type="Employee Handbook", title="Employee Handbook"))
    file_service.write_artifact(doc_id, "final", final or HANDBOOK)

    def done(s):
        s.status = "completed"

    file_service.update_status(doc_id, done)
    return doc_id


# ---------------------------------------------------------------------------- chunker
def test_chunker_heading_paths_and_skips_empty_sections():
    chunks = DocumentChunker().chunk("doc", HANDBOOK)
    assert [c.section_title for c in chunks] == ["Employee Handbook", "1.1 Core hours", "2. Leave Policy", "3. Expenses"]
    core = chunks[1]
    assert core.heading_path == ["Employee Handbook", "1. Working Hours", "1.1 Core hours"]  # empty parent kept in the path
    assert core.embed_text.startswith("Employee Handbook > Employee Handbook > 1. Working Hours > 1.1 Core hours\n\n")
    assert chunks[2].heading_path == ["Employee Handbook", "2. Leave Policy"]  # sibling pops the deeper heading
    assert (chunks[2].page_start, chunks[2].page_end) == (2, 3)
    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]


def test_chunk_ids_are_stable():
    a = DocumentChunker().chunk("doc", HANDBOOK)
    b = DocumentChunker().chunk("doc", HANDBOOK)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert chunk_uuid("doc", 0) != chunk_uuid("other", 0)


def test_split_text_respects_limit_keeps_all_words_and_overlaps():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(8))
    pieces = split_text(text, max_chars=500, overlap=80)
    assert len(pieces) > 1 and all(len(p) <= 500 + 5 for p in pieces)
    joined = " ".join(pieces)
    assert all(f"Paragraph {i}." in joined for i in range(8))  # nothing lost
    assert pieces[1].startswith("… ")  # continuation marker from the overlap
    assert split_text("short", 500, 80) == ["short"] and split_text("   ", 500, 80) == []


def test_split_text_handles_one_giant_sentence_and_no_overlap():
    giant = "x" * 3000  # no spaces, no sentence ends
    pieces = split_text(giant, max_chars=1000, overlap=0)
    assert all(len(p) <= 1000 for p in pieces) and "".join(pieces) == giant


# ------------------------------------------------------------------------- ThinkFilter
@pytest.mark.parametrize("pieces,expected", [
    (["Hello ", "world"], "Hello world"),
    (["<think>secret reasoning</think>\n\nThe answer."], "The answer."),
    (["<thi", "nk>hidden", " stuff</th", "ink>", "\n\nAnswer ", "here"], "Answer here"),
    (["Before <think>x</think>After"], "Before After"),
    (["<think>never closed"], ""),
    (["a < b and 5 > 3"], "a < b and 5 > 3"),
])
def test_think_filter(pieces, expected):
    f = ThinkFilter()
    out = "".join(f.feed(p) for p in pieces) + f.flush()
    assert out == expected


# ----------------------------------------------------------------------------- Qdrant
def test_store_search_filter_replace_delete_and_count():
    store = QdrantStore(make_settings())
    emb = FakeEmbedder()
    a = DocumentChunker().chunk("docA", HANDBOOK)
    other = {"document_title": "IT Policy", "sections": [{"id": "s1", "title": "Passwords", "level": 1, "content": "Passwords must be changed every 90 days and never shared."}]}
    b = DocumentChunker().chunk("docB", other)
    store.replace_document("docA", a, emb.embed_documents([c.embed_text for c in a]))
    store.replace_document("docB", b, emb.embed_documents([c.embed_text for c in b]))
    assert store.count() == len(a) + len(b) and store.count("docA") == len(a)

    hits = store.search(emb.embed_query("how many days of annual leave"), top_k=3, min_score=0.2)
    assert hits[0].payload["section_title"] == "2. Leave Policy" and hits[0].score >= hits[-1].score >= 0.2
    assert hits[0].payload["doc_id"] == "docA" and "24 days" in hits[0].payload["text"]

    only_b = store.search(emb.embed_query("annual leave days"), top_k=5, min_score=0.0, doc_ids=["docB"])
    assert {h.payload["doc_id"] for h in only_b} == {"docB"}  # filter respected

    store.replace_document("docA", a, emb.embed_documents([c.embed_text for c in a]))
    assert store.count("docA") == len(a)  # re-publishing replaces, never duplicates
    store.delete_document("docA")
    assert store.count("docA") == 0 and store.count("docB") == len(b)
    assert store.search(emb.embed_query("zebra giraffe"), top_k=3, min_score=0.5) == []  # nothing relevant


def test_store_rejects_dimension_change():
    store = QdrantStore(make_settings())
    store.ensure_collection(8)
    with pytest.raises(VectorStoreError, match="8-dimension"):
        store.ensure_collection(16)


def test_embedded_storage_persists_on_disk(tmp_path):
    settings = make_settings(qdrant_path=str(tmp_path / "q"))
    emb = FakeEmbedder()
    chunks = DocumentChunker().chunk("doc", HANDBOOK)
    first = QdrantStore(settings)
    first.replace_document("doc", chunks, emb.embed_documents([c.embed_text for c in chunks]))
    first.close()
    assert QdrantStore(settings).count("doc") == len(chunks)  # survives a restart


# -------------------------------------------------------------------------- retriever
def test_followup_question_borrows_previous_topic():
    history = [ChatTurn(role="user", content="How many days of annual leave do I get?"), ChatTurn(role="assistant", content="24 days.")]
    assert "annual leave" in Retriever.build_query("and carry over?", history)
    long_q = "Where do I submit my travel expense claims every month?"
    assert Retriever.build_query(long_q, history) == long_q  # a full question stands alone
    assert Retriever.build_query("and carry over?", []) == "and carry over?"


# ------------------------------------------------------------------------ chat service
def run(service, question, history=None, doc_ids=None):
    return list(service.stream_answer(ChatRequest(question=question, history=history or [], doc_ids=doc_ids)))


def test_answer_streams_sources_then_tokens_then_done():
    llm = FakeLLM()
    runtime = make_runtime(llm=llm)
    doc_chunks = DocumentChunker().chunk("docA", HANDBOOK)
    runtime.store.replace_document("docA", doc_chunks, runtime.embedder.embed_documents([c.embed_text for c in doc_chunks]))

    events = run(runtime.service, "How many days of annual leave do employees get?")
    assert [e["type"] for e in events][0] == "sources" and events[-1]["type"] == "done"
    sources = events[0]["sources"]
    assert sources[0]["n"] == 1 and sources[0]["section_title"] == "2. Leave Policy" and sources[0]["page_start"] == 2
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Employees get 24 days [1]."
    assert events[-1]["retrieved"] == len(sources) and events[-1]["model"] == "qwen3:4b"

    call = llm.calls[0]
    assert call["think"] is False and call["model"] == "qwen3:4b"
    system, user = call["messages"][0], call["messages"][-1]
    assert system["role"] == "system" and "ONLY the numbered context" in system["content"]
    assert "[1] Employee Handbook > Employee Handbook > 2. Leave Policy (pp. 2-3)" in user["content"]
    assert "24 days of paid annual leave" in user["content"] and user["content"].endswith("/no_think")


def test_no_relevant_context_never_calls_the_model():
    llm = FakeLLM()
    runtime = make_runtime(llm=llm)
    chunks = DocumentChunker().chunk("docA", HANDBOOK)
    runtime.store.replace_document("docA", chunks, runtime.embedder.embed_documents([c.embed_text for c in chunks]))
    events = run(runtime.service, "Who won the football world cup")
    assert llm.calls == []  # no context -> no LLM call, so nothing can be invented
    assert events[0] == {"type": "sources", "sources": []}
    assert "".join(e["text"] for e in events if e["type"] == "token") == NO_ANSWER_TEXT
    assert events[-1]["type"] == "done" and events[-1]["retrieved"] == 0


def test_empty_knowledge_base_gives_not_found():
    llm = FakeLLM()
    events = run(make_runtime(llm=llm).service, "How many days of annual leave?")
    assert llm.calls == [] and events[-1]["type"] == "done"


def test_history_is_trimmed_and_sent_before_the_question():
    llm = FakeLLM()
    runtime = make_runtime(llm=llm, settings=make_settings(max_history_turns=1))
    chunks = DocumentChunker().chunk("docA", HANDBOOK)
    runtime.store.replace_document("docA", chunks, runtime.embedder.embed_documents([c.embed_text for c in chunks]))
    history = [ChatTurn(role="user" if i % 2 == 0 else "assistant", content=f"turn {i}") for i in range(8)]
    run(runtime.service, "annual leave days?", history=history)
    msgs = llm.calls[0]["messages"]
    assert [m["content"] for m in msgs[1:-1]] == ["turn 6", "turn 7"]  # only the last turn pair survives


def test_qwen3_reasoning_text_is_hidden_from_the_employee():
    llm = FakeLLM(pieces=["<think>let me think about leave", "</think>\n\n", "24 days [1]."])
    runtime = make_runtime(llm=llm)
    chunks = DocumentChunker().chunk("docA", HANDBOOK)
    runtime.store.replace_document("docA", chunks, runtime.embedder.embed_documents([c.embed_text for c in chunks]))
    events = run(runtime.service, "annual leave days")
    assert "".join(e["text"] for e in events if e["type"] == "token") == "24 days [1]."


def test_failures_become_a_final_error_event():
    chunks = DocumentChunker().chunk("docA", HANDBOOK)

    def runtime_with(llm):
        r = make_runtime(llm=llm)
        r.store.replace_document("docA", chunks, r.embedder.embed_documents([c.embed_text for c in chunks]))
        return r

    down = run(runtime_with(FakeLLM(error=OllamaUnavailableError("x"))).service, "annual leave days")
    assert down[-1]["type"] == "error" and "not reachable" in down[-1]["message"]
    missing = run(runtime_with(FakeLLM(error=OllamaError("Model 'qwen3:4b' was not found in Ollama. Run: ollama pull qwen3:4b"))).service, "annual leave days")
    assert "ollama pull qwen3:4b" in missing[-1]["message"]
    boom = run(runtime_with(FakeLLM(error=RuntimeError("secret internals"))).service, "annual leave days")
    assert boom[-1]["type"] == "error" and "secret internals" not in boom[-1]["message"]  # internals are not leaked


def test_request_validation():
    with pytest.raises(ValueError):
        ChatRequest(question="   ")
    with pytest.raises(ValueError):
        ChatRequest(question="x" * 5000)
    assert ChatRequest(question="  hi  ").question == "hi"


# --------------------------------------------------------------- publish / unpublish
def test_index_document_lifecycle(rt):
    doc_id = published_doc("Life.pdf")
    chatbot.begin_indexing(doc_id)
    assert file_service.read_status(doc_id).chat.state == "indexing"
    result = chatbot.index_document(doc_id, rt)
    st = file_service.read_status(doc_id).chat
    assert result.chunks == 4 and (st.state, st.chunks, st.embedding_model) == ("indexed", 4, "fake-bge-m3")
    assert rt.store.count(doc_id) == 4
    chunks_file = file_service.read_artifact(doc_id, "chunks")
    assert chunks_file["chunk_count"] == 4 and chunks_file["chunks"][2]["text"].startswith("Full-time employees")
    assert file_service.artifact_path(doc_id, "chunks").name == "Life_chunks.json"
    assert [d.doc_id for d in chatbot.published_documents()] == [doc_id]

    chatbot.unindex_document(doc_id, rt)
    assert rt.store.count(doc_id) == 0 and file_service.read_status(doc_id).chat.state == "none"


def test_begin_indexing_refuses_bad_states(rt):
    doc_id = pipeline.submit_document("Raw.pdf", make_pdf(), UserInfo(document_type="x"))
    with pytest.raises(chatbot.IndexingError, match="still being processed"):
        chatbot.begin_indexing(doc_id)

    def done(s):
        s.status = "completed"

    file_service.update_status(doc_id, done)
    with pytest.raises(chatbot.IndexingError, match="no final"):
        chatbot.begin_indexing(doc_id)


def test_failed_indexing_leaves_nothing_searchable(rt):
    doc_id = published_doc("Bad.pdf")
    broken = make_runtime(embedder=BrokenEmbedder())
    broken.store = rt.store
    chatbot.begin_indexing(doc_id)
    result = chatbot.index_document(doc_id, broken)
    st = file_service.read_status(doc_id).chat
    assert result.chunks == 0 and st.state == "failed" and "ollama pull bge-m3" in st.error
    assert rt.store.count(doc_id) == 0


def test_republish_replaces_old_chunks(rt):
    doc_id = published_doc("Again.pdf")
    chatbot.begin_indexing(doc_id)
    chatbot.index_document(doc_id, rt)
    updated = {**HANDBOOK, "sections": HANDBOOK["sections"][:3]}
    file_service.write_artifact(doc_id, "final", updated)
    chatbot.begin_indexing(doc_id)
    chatbot.index_document(doc_id, rt)
    assert rt.store.count(doc_id) == 2 and file_service.read_status(doc_id).chat.chunks == 2


def test_restart_marks_interrupted_indexing_failed(rt):
    doc_id = published_doc("Restart.pdf")
    chatbot.begin_indexing(doc_id)
    pipeline.recover_interrupted_jobs()
    st = file_service.read_status(doc_id).chat
    assert st.state == "failed" and "restart" in st.error


# --------------------------------------------------------------------------- HTTP API
@pytest.fixture()
def client(rt):
    with TestClient(app) as c:
        yield c


def parse_ndjson(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_http_publish_chat_unpublish(client, rt):
    doc_id = published_doc("Http.pdf")
    r = client.post(f"/api/v1/documents/{doc_id}/index")  # background task runs before the response returns
    assert r.status_code == 202
    detail = client.get(f"/api/v1/documents/{doc_id}").json()
    assert detail["chat"]["state"] == "indexed" and detail["chat"]["chunks"] == 4 and detail["artifacts"]["chunks"]
    assert client.get(f"/api/v1/documents/{doc_id}/artifacts/chunks").json()["chunk_count"] == 4

    docs = client.get("/api/v1/chat/documents").json()
    assert [(d["doc_id"], d["chunks"]) for d in docs] == [(doc_id, 4)]

    resp = client.post("/api/v1/chat", json={"question": "How many days of annual leave do employees get?"})
    assert resp.status_code == 200 and resp.headers["content-type"].startswith("application/x-ndjson")
    assert resp.headers["x-accel-buffering"] == "no"
    events = parse_ndjson(resp)
    assert events[0]["type"] == "sources" and events[0]["sources"][0]["doc_id"] == doc_id
    assert events[-1]["type"] == "done"
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Employees get 24 days [1]."

    scoped = parse_ndjson(client.post("/api/v1/chat", json={"question": "annual leave", "doc_ids": ["nothing-here"]}))
    assert scoped[0]["sources"] == []  # filtered to a document that is not published

    assert client.delete(f"/api/v1/documents/{doc_id}/index").status_code == 204
    assert client.get("/api/v1/chat/documents").json() == []
    assert rt.store.count() == 0


def test_http_errors_and_validation(client):
    assert client.post("/api/v1/documents/nope/index").status_code == 404
    assert client.delete("/api/v1/documents/nope/index").status_code == 404
    raw = pipeline.submit_document("Raw2.pdf", make_pdf(), UserInfo(document_type="x"))
    assert client.post(f"/api/v1/documents/{raw}/index").status_code == 409  # still pending / no final JSON
    assert client.post("/api/v1/chat", json={"question": "  "}).status_code == 422
    assert client.post("/api/v1/chat", json={}).status_code == 422
    assert client.post("/api/v1/chat", json={"question": "x" * 3000}).status_code == 422


def test_http_reprocess_and_delete_remove_the_document_from_the_chatbot(client, rt, monkeypatch):
    monkeypatch.setattr(pc, "PARSERS", {"parser_1": FakeParser("parser_1"), "parser_2": FakeParser("parser_2"), "parser_3": PyMuPDFParser()})
    doc_id = published_doc("Gone.pdf")
    client.post(f"/api/v1/documents/{doc_id}/index")
    assert rt.store.count(doc_id) == 4

    assert client.post(f"/api/v1/documents/{doc_id}/reprocess").status_code == 202
    assert rt.store.count(doc_id) == 0  # stale content left the chatbot
    st = client.get(f"/api/v1/documents/{doc_id}").json()
    assert st["chat"]["state"] == "none" and not st["artifacts"]["chunks"]

    doc2 = published_doc("Gone2.pdf")
    client.post(f"/api/v1/documents/{doc2}/index")
    assert client.delete(f"/api/v1/documents/{doc2}").status_code == 204
    assert rt.store.count(doc2) == 0


def test_http_reprocess_is_blocked_if_qdrant_is_unreachable(client, rt, monkeypatch):
    doc_id = published_doc("Stuck.pdf")
    client.post(f"/api/v1/documents/{doc_id}/index")

    def down(_doc_id):
        raise VectorStoreError("Qdrant error while removing a document: connection refused")

    monkeypatch.setattr(rt.store, "delete_document", down)
    r = client.post(f"/api/v1/documents/{doc_id}/reprocess")
    assert r.status_code == 503 and "connection refused" in r.json()["detail"]
    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 503  # nothing was deleted
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 200


def test_health_reports_chat_readiness(client):
    h = client.get("/api/health").json()
    assert h["ollama"]["available"] is False  # no Ollama in the tests
    chat = h["chat"]
    assert chat["embedding_model"]["model"] == "bge-m3" and chat["embedding_model"]["installed"] is False
    assert chat["chat_model"]["model"] == "qwen3:4b"
    assert chat["qdrant"]["available"] is True and chat["qdrant"]["mode"] == "embedded"
    assert chat["in_sync"] is True and chat["published_documents"] == 0


def test_health_detects_status_and_qdrant_out_of_sync(client, rt):
    """Documents say 'published' but Qdrant was wiped / pointed elsewhere: the UI must be able to tell."""
    doc_id = published_doc("Drift.pdf")
    client.post(f"/api/v1/documents/{doc_id}/index")
    assert client.get("/api/health").json()["chat"]["in_sync"] is True
    rt.store.delete_document(doc_id)  # vectors disappear behind the app's back
    chat = client.get("/api/health").json()["chat"]
    assert chat["in_sync"] is False and chat["published_documents"] == 1 and chat["qdrant"]["chunks"] == 0


# ------------------------------------------------------------ real Ollama HTTP client
def mock_ollama(handler) -> OllamaService:
    svc = OllamaService(base_url="http://ollama.test")
    svc._client = httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    return svc


def test_ollama_embed_parses_and_reports_errors():
    seen = {}

    def ok(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    assert mock_ollama(ok).embed("bge-m3", ["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
    assert seen == {"model": "bge-m3", "input": ["a", "b"]}
    with pytest.raises(OllamaError, match="ollama pull bge-m3"):
        mock_ollama(lambda r: httpx.Response(404, json={"error": "not found"})).embed("bge-m3", ["a"])
    with pytest.raises(OllamaError, match="1 embeddings for 2"):
        mock_ollama(lambda r: httpx.Response(200, json={"embeddings": [[1.0]]})).embed("bge-m3", ["a", "b"])

    def refuse(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(OllamaUnavailableError):
        mock_ollama(refuse).embed("bge-m3", ["a"])


def ndjson(*objs) -> bytes:
    return ("\n".join(json.dumps(o) for o in objs) + "\n").encode()


def test_ollama_chat_stream_yields_pieces_and_sends_think_false():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, content=ndjson(
            {"message": {"content": "Hel"}, "done": False}, {"message": {"content": "lo"}, "done": False},
            {"message": {"content": ""}, "done": True}))

    out = list(mock_ollama(handler).chat_stream("qwen3:4b", [{"role": "user", "content": "hi"}], num_ctx=4096, think=False))
    assert out == ["Hel", "lo"]
    assert seen["think"] is False and seen["stream"] is True and seen["options"]["num_ctx"] == 4096


def test_ollama_chat_stream_retries_without_think_on_old_servers():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "json: unknown field \"think\""})
        return httpx.Response(200, content=ndjson({"message": {"content": "ok"}, "done": True}))

    assert list(mock_ollama(handler).chat_stream("qwen3:4b", [])) == ["ok"]
    assert "think" in bodies[0] and "think" not in bodies[1]


def test_ollama_chat_stream_errors():
    with pytest.raises(OllamaError, match="ollama pull qwen3:4b"):
        list(mock_ollama(lambda r: httpx.Response(404, json={"error": "x"})).chat_stream("qwen3:4b", []))
    with pytest.raises(OllamaError, match="out of memory"):
        list(mock_ollama(lambda r: httpx.Response(200, content=ndjson({"error": "out of memory"}))).chat_stream("m", []))
