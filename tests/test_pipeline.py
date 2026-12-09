"""Tests. Docling/Marker (model downloads) and Ollama are replaced by fakes; PyMuPDF is real."""
import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.modules.document_processing import main as pipeline
from app.modules.document_processing import pipeline_controller as pc
from app.modules.document_processing.comparison.discrepancy_comparator import compare
from app.modules.document_processing.input_manager import load_combined_input
from app.modules.document_processing.models.processing_models import (
    AuditReport,
    FinalDraft,
    ParserUnsupportedError,
    Section,
    UserInfo,
)
from app.modules.document_processing.parsers import BaseParser, ExtractedContent
from app.modules.document_processing.parsers.parser_1 import DoclingParser
from app.modules.document_processing.parsers.parser_2 import MarkerParser
from app.modules.document_processing.parsers.parser_3 import PyMuPDFParser
from app.modules.document_processing.services import file_service, json_validator
from app.modules.document_processing.services.ollama_service import OllamaError, shrink_to_budget
from tests.conftest import make_pdf

INFO = UserInfo(document_type="Employee Handbook")


# --------------------------------------------------------------------------- fakes
class FakeParser(BaseParser):
    """Stands in for Docling / Marker (which need model downloads)."""

    label = "Fake"
    method = "fake"
    supported_extensions = frozenset({".pdf", ".txt", ".docx"})
    heavy = True

    def __init__(self, key, fail=False):
        self.key, self.fail = key, fail

    def _extract(self, combined):
        if self.fail:
            raise RuntimeError("broken parser")
        return ExtractedContent(
            title="Employee Handbook",
            sections=[
                Section(title="1. Working Hours", level=2, content="Standard hours are 9:00 to 17:30.", page_start=1),
                Section(title="2. Leave Policy", level=2, content="24 days of paid annual leave.", page_start=2),
            ],
        )


class FakeOllama:
    """Stands in for OllamaService (auditors + reconciler)."""

    def __init__(self, fail=(), garbage_final=False):
        self.fail, self.garbage_final, self.calls = set(fail), garbage_final, []

    def is_available(self):
        return True

    def close(self):
        pass

    def chat_validated(self, model, system, user, schema, **_):
        name = schema.__name__
        self.calls.append((name, model))
        if name in self.fail:
            raise OllamaError(f"fake failure for {name}")
        if name == "AuditReport":
            kind = "structure" if "STRUCTURE AUDITOR" in system else "content"
            return AuditReport.model_validate({
                "audit_type": kind,
                "parsers": {
                    "parser_1": {"score": 40, "issues": [{"section_ref": "Code of Conduct", "severity": "high", "description": "missing"}]},
                    "parser_2": {"score": 85, "issues": []},
                    "parser_3": {"score": 95, "issues": []},
                    "parser_9": {"score": 1},  # stray parser must be dropped
                },
                "recommended_parser": "parser_3",
                "summary": "ok",
            })
        if name == "FinalDraft":
            if self.garbage_final:
                return FinalDraft.model_validate({"sections": []})
            return FinalDraft.model_validate({
                "document_title": "Employee Handbook",
                "sections": [
                    {"title": "1. Working Hours", "level": 1, "content": "", "content_from": "parser_3:s2"},
                    {"title": "2. Leave Policy", "level": 1, "content": "Corrected leave text …[truncated]", "content_from": "parser_3:s3"},
                ],
                "reconciliation_notes": ["used parser_3"],
                "confidence": 92,
            })
        raise AssertionError(f"unexpected schema {name}")


@pytest.fixture()
def fake_heavy_parsers(monkeypatch):
    monkeypatch.setattr(pc, "PARSERS", {"parser_1": FakeParser("parser_1"), "parser_2": FakeParser("parser_2"), "parser_3": PyMuPDFParser()})


def make_doc(name="Employee_Handbook.pdf", data=None):
    return pipeline.submit_document(name, data or make_pdf(), INFO)


# ------------------------------------------------------------------- parser classes
def test_each_parser_is_its_own_class():
    assert [c.__name__ for c in (DoclingParser, MarkerParser, PyMuPDFParser)] == ["DoclingParser", "MarkerParser", "PyMuPDFParser"]
    assert all(issubclass(c, BaseParser) for c in (DoclingParser, MarkerParser, PyMuPDFParser))
    assert (DoclingParser.key, MarkerParser.key, PyMuPDFParser.key) == ("parser_1", "parser_2", "parser_3")
    assert (DoclingParser.heavy, MarkerParser.heavy, PyMuPDFParser.heavy) == (True, True, False)


def test_pymupdf_detects_headings_by_font_and_strips_noise():
    out = PyMuPDFParser().parse(load_combined_input(make_doc("pm.pdf")))
    assert [(s["title"], s["level"], s["page_start"]) for s in out["sections"]] == [
        ("Employee Handbook", 1, 1), ("1. Working Hours", 2, 1), ("2. Leave Policy", 2, 2),
        ("3. Code of Conduct", 2, 3), ("4. Contacts", 2, 4),
    ]
    assert out["sections"][1]["content"] == "Standard hours are 9:00 to 17:30.\n\nCore hours are 10:00 to 16:00."  # separate blocks -> paragraphs
    assert "ACME" not in "".join(s["content"] for s in out["sections"])
    assert out["metadata"]["parse_method"] == "pymupdf" and out["parser"] == "parser_3"
    assert out["document_title"] == "Employee Handbook"


def test_pymupdf_rejects_non_pdf():
    doc_id = make_doc("notes.txt", b"hello world")
    with pytest.raises(ParserUnsupportedError):
        PyMuPDFParser().parse(load_combined_input(doc_id))


def test_marker_markdown_split():
    md = (
        "{0}------------------------------------------------\n\n"
        '# <span id="page-0-0"></span>**Employee Handbook**\n\nWelcome.\n\n## 1. Hours\n\nNine to five.\n\n'
        "```\n# not a heading\n```\n\n"
        "{1}------------------------------------------------\n\n## 2. Leave\n\n24 days.\n"
    )
    b = MarkerParser().markdown_to_builder(md)
    s = b.build()
    assert [(x.title, x.level, x.page_start, x.page_end) for x in s] == [
        ("Employee Handbook", 1, 1, 1), ("1. Hours", 2, 1, 1), ("2. Leave", 2, 2, 2)]
    assert "# not a heading" in s[1].content  # fenced code is not split
    assert s[2].content == "24 days."


def test_docling_walks_document_tree(monkeypatch):
    def item(label, text="", page=1, level=None, marker=None):
        return SimpleNamespace(label=SimpleNamespace(value=label), text=text, prov=[SimpleNamespace(page_no=page)],
                               level=level, marker=marker, export_to_markdown=lambda doc=None: "| a | b |\n|---|---|")
    items = [item("page_header", "ACME"), item("title", "Employee Handbook"), item("text", "Welcome."),
             item("section_header", "1. Hours", level=1), item("text", "Nine to five."),
             item("list_item", "Core hours", marker="-"), item("table", page=2),
             item("section_header", "2. Leave", page=2, level=1), item("text", "24 days.", page=2)]
    fake_doc = SimpleNamespace(iterate_items=lambda: [(i, 0) for i in items])
    parser = DoclingParser()
    monkeypatch.setattr(parser, "_convert", lambda path: fake_doc)
    out = parser.parse(load_combined_input(make_doc("dl.pdf")))
    assert [s["title"] for s in out["sections"]] == ["Preamble", "1. Hours", "2. Leave"]
    assert out["document_title"] == "Employee Handbook"
    assert out["sections"][1]["content"] == "Nine to five.\n\n- Core hours\n\n| a | b |\n|---|---|"
    assert out["sections"][1]["page_end"] == 2 and "ACME" not in str(out)
    assert out["metadata"]["parse_method"] == "docling"


# ---------------------------------------------------------------------- unit tests
def test_json_validator_handles_fences_and_prose():
    assert json_validator.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert json_validator.extract_json('Sure! {"a": 2} hope that helps') == {"a": 2}
    with pytest.raises(json_validator.JSONValidationError):
        json_validator.extract_json("no json here")


def test_tolerant_models_coerce_llm_output():
    r = AuditReport.model_validate({"parsers": {"parser_1": {"score": "0.8", "issues": ["bad heading"]}}})
    assert r.parsers["parser_1"].score == 80.0 and r.parsers["parser_1"].issues[0].description == "bad heading"


def test_shrink_to_budget():
    shrunk, truncated = shrink_to_budget({"a": "x" * 5000, "b": ["y" * 5000]}, 3000)
    assert truncated and len(str(shrunk)) < 3500
    assert not shrink_to_budget({"a": "short"}, 3000)[1]


def test_comparator_finds_consensus_and_conflicts():
    s = {"parsers": {"parser_1": {"score": 90, "issues": [{"section_ref": "Leave Policy", "severity": "medium", "description": "x"}]},
                     "parser_2": {"score": 50, "issues": []}}, "recommended_parser": "parser_1"}
    c = {"parsers": {"parser_1": {"score": 60, "issues": [{"section_ref": "leave policy", "severity": "high", "description": "y"}]},
                     "parser_2": {"score": 55, "issues": []}}, "recommended_parser": "parser_2"}
    r = compare(s, c)
    assert r["consensus_issues"][0]["severity"] == "high" and r["recommendation_conflict"] is True
    assert any(x["type"] == "score_disagreement" for x in r["conflicts"])
    assert compare(s, {"audit_type": "content", "parsers": {}, "error": "boom"})["audits_available"] == {"structure": True, "content": False}


# ------------------------------------------------------------------- pipeline tests
def test_full_pipeline(fake_heavy_parsers):
    doc_id = make_doc("full.pdf")
    fake = FakeOllama()
    status = pipeline.run_pipeline(doc_id, fake)
    assert status.status == "completed", [(s.key, s.status, s.error) for s in status.steps]
    assert all(file_service.artifact_exists(doc_id, k) for k in file_service.ARTIFACT_PATHS if k != "chunks")  # chunks = Phase 2 only
    # file names follow <document>_<process>.<ext>
    assert file_service.artifact_path(doc_id, "parser_1").name == "full_parser_1.json"
    assert file_service.artifact_path(doc_id, "final").name == "full_final_structured.json"
    # Qwen 1 = content auditor, Qwen 2 = structure auditor
    audits = {k: file_service.read_artifact(doc_id, k) for k in ("structure_audit", "content_audit")}
    assert audits["structure_audit"]["audit_type"] == "structure" and audits["content_audit"]["audit_type"] == "content"
    assert set(audits["structure_audit"]["parsers"]) == {"parser_1", "parser_2", "parser_3"}  # stray parser_9 dropped
    final = file_service.read_artifact(doc_id, "final")
    assert final["reconciliation_method"] == "llm" and final["confidence"] == 0.92
    assert "Standard hours" in final["sections"][0]["content"]  # content_from resolved
    assert "[truncated]" not in final["sections"][1]["content"]  # repaired from parser


def test_audit_models_are_assigned_by_role(fake_heavy_parsers, monkeypatch):
    from app.modules.document_processing.models.processing_models import settings
    monkeypatch.setattr(settings, "qwen1_model", "content-model")
    monkeypatch.setattr(settings, "qwen2_model", "structure-model")
    monkeypatch.setattr(settings, "qwen3_model", "final-model")
    fake = FakeOllama()
    pipeline.run_pipeline(make_doc("roles.pdf"), fake)
    models = {m for _, m in fake.calls}
    assert models == {"content-model", "structure-model", "final-model"}


def test_pipeline_survives_when_ollama_is_down(fake_heavy_parsers):
    status = pipeline.run_pipeline(make_doc("down.pdf"))  # real OllamaService -> connection refused
    assert status.status == "completed_with_warnings"
    steps = {s.key: s for s in status.steps}
    assert all(steps[k].status == "completed" for k in ("parser_1", "parser_2", "parser_3"))  # parsers don't need Ollama
    assert steps["structure_audit"].status == "failed" and steps["structure_audit"].fallback_used
    assert steps["final_reconciliation"].fallback_used
    final = file_service.read_artifact(status.doc_id, "final")
    assert final["reconciliation_method"] == "fallback" and final["base_parser"] in ("parser_1", "parser_2", "parser_3")
    assert file_service.read_artifact(status.doc_id, "structure_audit")["error"]


def test_failed_parser_and_bad_reconciler_output(monkeypatch):
    monkeypatch.setattr(pc, "PARSERS", {"parser_1": FakeParser("parser_1", fail=True), "parser_2": FakeParser("parser_2"), "parser_3": PyMuPDFParser()})
    status = pipeline.run_pipeline(make_doc("partial.pdf"), FakeOllama(garbage_final=True))
    steps = {s.key: s for s in status.steps}
    assert steps["parser_1"].status == "failed" and steps["parser_1"].attempts == 2  # retried once
    assert steps["parser_2"].status == "completed"
    final = file_service.read_artifact(status.doc_id, "final")
    assert final["reconciliation_method"] == "fallback" and final["base_parser"] == "parser_3"  # best audit score


def test_unsupported_file_type_is_skipped_without_retry(fake_heavy_parsers):
    """A .txt file: PyMuPDF cannot read it. That is a skip (1 attempt), not a crash."""
    doc_id = pipeline.submit_document("notes.txt", b"HANDBOOK\n\n1. Hours\n9 to 5.\n", INFO)
    status = pipeline.run_pipeline(doc_id, FakeOllama())
    steps = {s.key: s for s in status.steps}
    assert steps["parser_3"].status == "failed" and steps["parser_3"].attempts == 1
    assert "supports .pdf only" in steps["parser_3"].error
    assert status.status == "completed_with_warnings"  # other parsers carried on


def test_all_parsers_failing_aborts(monkeypatch):
    monkeypatch.setattr(pc, "PARSERS", {k: FakeParser(k, fail=True) for k in ("parser_1", "parser_2", "parser_3")})
    status = pipeline.run_pipeline(make_doc("abort.pdf"), FakeOllama())
    assert status.status == "failed" and "parsers failed" in status.error
    assert {s.status for s in status.steps if s.key in ("structure_audit", "final_reconciliation")} == {"skipped"}


# ------------------------------------------------------------------------- API tests
@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_api_upload_status_artifacts_and_delete(client, fake_heavy_parsers):
    r = client.post("/api/v1/documents", files={"file": ("Employee_Handbook.pdf", io.BytesIO(make_pdf()), "application/pdf")},
                    data={"document_type": "Employee Handbook", "title": "My Handbook"})
    assert r.status_code == 202, r.text
    doc_id = r.json()["doc_id"]
    assert doc_id.startswith("Employee_Handbook")
    d = client.get(f"/api/v1/documents/{doc_id}").json()  # background task already ran (Ollama down -> fallback)
    assert d["status"] == "completed_with_warnings" and d["artifacts"]["final"] and d["artifacts"]["parser_3"]
    assert client.get(f"/api/v1/documents/{doc_id}/artifacts/final").json()["document_title"] == "My Handbook"
    assert client.get(f"/api/v1/documents/{doc_id}/artifacts/nope").status_code == 404
    assert client.get(f"/api/v1/documents/{doc_id}/original").status_code == 200
    assert client.post(f"/api/v1/documents/{doc_id}/reprocess").status_code == 202
    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404


def test_api_validation_and_safety(client):
    assert client.post("/api/v1/documents", files={"file": ("x.exe", b"abc")}, data={"document_type": "t"}).status_code == 400
    assert client.post("/api/v1/documents", files={"file": ("x.txt", b"")}, data={"document_type": "t"}).status_code == 400
    assert client.post("/api/v1/documents", files={"file": ("x.txt", b"abc")}, data={"document_type": "  "}).status_code == 422
    assert client.get("/api/v1/documents/..%2F..%2Fetc").status_code == 404
    h = client.get("/api/health").json()
    assert h["ollama"]["available"] is False and set(h["ollama"]["models"]) == {
        "qwen_1_content_audit", "qwen_2_structure_audit", "qwen_3_reconciliation"}


def test_duplicate_names_get_unique_ids():
    a, b = make_doc("Dup.pdf"), make_doc("Dup.pdf")
    assert a != b and b.startswith("Dup")


def test_pymupdf_on_realistic_runbook():
    """Regression: bullets must not become headings and a 3-page running header must be stripped."""
    from pathlib import Path

    data = (Path(__file__).parent / "sample_docs" / "Build_and_Release_Runbook.pdf").read_bytes()
    doc_id = pipeline.submit_document("Runbook.pdf", data, UserInfo(document_type="Manual / SOP"))
    out = PyMuPDFParser().parse(load_combined_input(doc_id))
    titles = [s["title"] for s in out["sections"]]
    assert titles[0] == "Build and Release Runbook" and "Preamble" not in titles  # header not leaked
    assert not any(t.strip() in {"•", "-", "–"} for t in titles)
    assert [t for t in titles if t[:2] in ("1.", "2.", "3.", "4.", "5.", "6.", "7.")] == [
        "1. Purpose and Scope", "2. Prerequisites", "2.1 Server requirements", "2.2 Required software",
        "3. Taking a Build", "3.1 Pull the latest code", "3.2 Install dependencies", "3.3 Build the client",
        "4. Deploying the Release", "4.1 Restart the API", "4.2 Verify the release", "5. Troubleshooting",
        "6. Rollback", "7. Contacts"]
    software = next(s for s in out["sections"] if s["title"] == "2.2 Required software")
    assert "• Python 3.11 or newer with the venv module" in software["content"]
    assert "ACME Engineering" not in "".join(s["content"] for s in out["sections"])
