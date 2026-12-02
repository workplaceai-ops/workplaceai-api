"""Compares the structure and content audit JSON files and builds the discrepancy report.

Pure Python, no LLM. The two auditors work independently, so where they agree on a
problem it is very likely real; where only one raises it, or where they disagree about
a parser's quality, the final reconciler is told to check it against the original.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Optional

from ..models.processing_models import utc_now

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}
SCORE_GAP_THRESHOLD = 20.0
DESCRIPTION_MATCH_RATIO = 0.6


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


def _same_issue(a: dict, b: dict) -> bool:
    ra, rb = _norm(a.get("section_ref", "")), _norm(b.get("section_ref", ""))
    if ra and rb:
        return ra == rb or ra in rb or rb in ra
    da, db = _norm(a.get("description", "")), _norm(b.get("description", ""))
    return bool(da and db and SequenceMatcher(None, da, db).ratio() >= DESCRIPTION_MATCH_RATIO)


def _max_severity(*issues: dict) -> str:
    return max((i.get("severity", "medium") for i in issues), key=lambda s: SEVERITY_RANK.get(s, 2))


def _usable(audit: Optional[dict]) -> bool:
    return bool(audit) and not audit.get("error") and bool(audit.get("parsers"))


def _match_issues(structure_issues: list[dict], content_issues: list[dict]):
    consensus, s_only = [], []
    unmatched = list(content_issues)
    for s in structure_issues:
        match = next((c for c in unmatched if _same_issue(s, c)), None)
        if match is None:
            s_only.append(s)
        else:
            unmatched.remove(match)
            consensus.append(
                {
                    "section_ref": s.get("section_ref") or match.get("section_ref", ""),
                    "severity": _max_severity(s, match),
                    "structure_issue": s,
                    "content_issue": match,
                }
            )
    return consensus, s_only, unmatched


def compare(structure_audit: Optional[dict], content_audit: Optional[dict]) -> dict[str, Any]:
    s_ok, c_ok = _usable(structure_audit), _usable(content_audit)
    s_parsers = (structure_audit or {}).get("parsers", {}) if s_ok else {}
    c_parsers = (content_audit or {}).get("parsers", {}) if c_ok else {}
    names = sorted(set(s_parsers) | set(c_parsers))

    comparison: dict[str, Any] = {}
    consensus_all: list[dict] = []
    s_only_all: list[dict] = []
    c_only_all: list[dict] = []
    conflicts: list[dict] = []

    for name in names:
        s = s_parsers.get(name, {})
        c = c_parsers.get(name, {})
        s_score, c_score = s.get("score"), c.get("score")
        scores = [x for x in (s_score, c_score) if x is not None]
        average = round(sum(scores) / len(scores), 1) if scores else None
        gap = round(abs(s_score - c_score), 1) if s_score is not None and c_score is not None else None

        consensus, s_only, c_only = _match_issues(s.get("issues", []), c.get("issues", []))
        consensus_all += [{"parser": name, **x} for x in consensus]
        s_only_all += [{"parser": name, **x} for x in s_only]
        c_only_all += [{"parser": name, **x} for x in c_only]

        high = sum(
            1
            for issue in [*s.get("issues", []), *c.get("issues", [])]
            if issue.get("severity") == "high"
        )
        comparison[name] = {
            "structure_score": s_score,
            "content_score": c_score,
            "average_score": average,
            "score_gap": gap,
            "structure_issue_count": len(s.get("issues", [])),
            "content_issue_count": len(c.get("issues", [])),
            "high_severity_count": high,
            "consensus_issue_count": len(consensus),
        }
        if gap is not None and gap >= SCORE_GAP_THRESHOLD:
            better = "structure" if s_score > c_score else "content"
            conflicts.append(
                {
                    "type": "score_disagreement",
                    "parser": name,
                    "detail": (
                        f"{name}: structure {s_score:g} vs content {c_score:g}. "
                        f"Its {'content' if better == 'structure' else 'structure'} is the weak side."
                    ),
                }
            )

    ranking = sorted(
        names,
        key=lambda n: (
            comparison[n]["average_score"] is None,
            -(comparison[n]["average_score"] or 0),
            comparison[n]["high_severity_count"],
        ),
    )
    rec_s = (structure_audit or {}).get("recommended_parser") if s_ok else None
    rec_c = (content_audit or {}).get("recommended_parser") if c_ok else None
    rec_conflict = bool(rec_s and rec_c and rec_s != rec_c)
    if rec_conflict:
        conflicts.append(
            {
                "type": "recommendation_disagreement",
                "parser": None,
                "detail": f"Structure auditor recommends {rec_s}; content auditor recommends {rec_c}.",
            }
        )

    top = ranking[0] if ranking and comparison[ranking[0]]["average_score"] is not None else None
    consensus_all.sort(key=lambda x: -SEVERITY_RANK.get(x["severity"], 2))

    return {
        "generated_at": utc_now(),
        "audits_available": {"structure": s_ok, "content": c_ok},
        "parser_comparison": comparison,
        "ranking": ranking,
        "recommended": {"structure": rec_s, "content": rec_c, "overall": top},
        "recommendation_conflict": rec_conflict,
        "conflicts": conflicts,
        "consensus_issues": consensus_all,
        "structure_only_issues": s_only_all,
        "content_only_issues": c_only_all,
        "summary": {
            "parsers_compared": len(names),
            "consensus_issues": len(consensus_all),
            "structure_only_issues": len(s_only_all),
            "content_only_issues": len(c_only_all),
            "conflicts": len(conflicts),
            "note": None
            if (s_ok and c_ok)
            else "At least one audit was unavailable; the comparison is partial.",
        },
    }
