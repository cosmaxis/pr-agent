"""Evidence-based S1-S5 finding severity: deterministic rubric and evidence validation.

The review model proposes a severity and the impact evidence behind it for each finding.
This module is the deterministic layer: it maps the impact class to the rubric severity,
requires the declared severity to match, requires the evidence fields for that severity,
and fingerprints the source facts of the finding so the same evidence always yields the same
identity. Confidence and the PR-wide risk level never take part in severity.

Severity classes (CTO rubric, 2026-01-02):

- S1 Critical: outage, data loss, security impact or a broken mandatory release safeguard.
- S2 High: verified customer impact or a broken core journey.
- S3 Medium: verified limitation with a workaround.
- S4 Low: minor impact or polish.
- S5 Question: missing evidence or a scope question, with an explicit question.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

SEVERITIES = ("S1", "S2", "S3", "S4", "S5")
SEVERITY_LABELS = {"S1": "Critical", "S2": "High", "S3": "Medium", "S4": "Low", "S5": "Question"}
# Lower rank is more severe.
SEVERITY_RANK = {severity: index for index, severity in enumerate(SEVERITIES)}

SEVERITY_BY_IMPACT_CLASS = {
    "outage": "S1",
    "data-loss": "S1",
    "security": "S1",
    "release-safeguard": "S1",
    "customer-impact": "S2",
    "core-journey": "S2",
    "limitation-workaround": "S3",
    "minor-polish": "S4",
    "missing-evidence": "S5",
    "scope-question": "S5",
}
IMPACT_CLASSES = tuple(SEVERITY_BY_IMPACT_CLASS)

EVIDENCE_FIELDS = ("impact_expected", "impact_trigger", "impact_observed", "impact_check")
REQUIRED_EVIDENCE = {
    "S1": EVIDENCE_FIELDS,
    "S2": EVIDENCE_FIELDS,
    "S3": EVIDENCE_FIELDS,
    "S4": EVIDENCE_FIELDS,
    # A question names what is unresolved; the answer is missing by definition.
    "S5": ("question",),
}
# Evidence fields that may exist on a finding record (S5 needs the explicit question).
EVIDENCE_RECORD_FIELDS = (*EVIDENCE_FIELDS, "question")
MAX_EVIDENCE_CHARS = 600
MAX_QUESTION_CHARS = 600

_SEVERITY_RE = re.compile(r"^s([1-5])$")
_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return _WHITESPACE_RE.sub(" ", value).strip()


def normalize_severity(value: Any) -> str | None:
    """Return the canonical S1..S5 code, or None when the value is not exactly one of them."""
    if not isinstance(value, str):
        return None
    match = _SEVERITY_RE.fullmatch(value.strip().lower())
    if not match:
        return None
    return f"S{int(match.group(1))}"


def normalize_impact_class(value: Any) -> str | None:
    """Return the canonical impact class, or None when the value is not a known class."""
    if not isinstance(value, str):
        return None
    normalized = _WHITESPACE_RE.sub(" ", value).strip().lower()
    return normalized if normalized in SEVERITY_BY_IMPACT_CLASS else None


def _has_source_location(finding: Mapping[str, Any]) -> bool:
    path = _clean_text(finding.get("path"))
    if not path:
        return False
    start = finding.get("line_start")
    start_ok = isinstance(start, int) and not isinstance(start, bool) and start >= 1
    anchor = _clean_text(finding.get("anchor_symbol"))
    return start_ok or bool(anchor)


def evidence_fingerprint(finding: Mapping[str, Any]) -> str:
    """Hash the source facts of a finding, independent of prose wording and severity claims.

    Covered: the normalized identity anchor (path, symbol, rule, cause), the line range and
    the quoted defective code. Model severity/class claims, confidence, the finding prose and
    the phrasing of the evidence fields do not change it, so a reworded finding with the same
    source facts keeps the same evidence identity.
    """
    existing_code = finding.get("existing_code")
    existing = existing_code.replace("\r\n", "\n").strip("\n") if isinstance(existing_code, str) else ""
    payload = {
        "path": _clean_text(finding.get("path")),
        "anchor_symbol": _clean_text(finding.get("anchor_symbol")).lower(),
        "anchor_rule": _clean_text(finding.get("anchor_rule")).lower(),
        "anchor_cause": _clean_text(finding.get("anchor_cause")).lower(),
        "line_start": finding.get("line_start") if isinstance(finding.get("line_start"), int) else None,
        "line_end": finding.get("line_end") if isinstance(finding.get("line_end"), int) else None,
        "existing_code": existing,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class SeverityAssessment:
    """Deterministic verdict for one finding's declared severity and evidence."""

    severity: str | None
    impact_class: str | None
    rubric_severity: str | None
    valid: bool
    problems: tuple[str, ...]
    evidence_hash: str

    @property
    def label(self) -> str:
        if self.severity:
            return f"{self.severity} {SEVERITY_LABELS[self.severity]}"
        return ""


def assess_finding(finding: Mapping[str, Any]) -> SeverityAssessment:
    """Validate a finding's severity claim against its impact evidence.

    Valid only when: severity is S1..S5, the impact class is known and maps to that severity,
    the evidence fields required for that severity are present and bounded, and the source
    location is defined. Anything else is invalid; callers must not coerce an invalid claim
    (or missing evidence) into a valid severity or into S5.
    """
    problems: list[str] = []
    raw_severity = finding.get("severity")
    severity = normalize_severity(raw_severity)
    if severity is None:
        problems.append("missing-severity" if raw_severity is None or raw_severity == "" else "unknown-severity")

    raw_class = finding.get("impact_class")
    impact_class = normalize_impact_class(raw_class)
    if impact_class is None:
        problems.append("missing-impact-class" if raw_class is None or raw_class == "" else "unknown-impact-class")

    rubric_severity = SEVERITY_BY_IMPACT_CLASS.get(impact_class) if impact_class else None
    if severity is not None and rubric_severity is not None and severity != rubric_severity:
        problems.append("severity-evidence-mismatch")

    if not _has_source_location(finding):
        problems.append("missing-source-location")

    present: set[str] = set()
    for key in EVIDENCE_RECORD_FIELDS:
        if key not in finding or finding.get(key) in (None, ""):
            continue
        raw = finding.get(key)
        if not isinstance(raw, str):
            problems.append(f"{key}-not-text")
            continue
        text = _clean_text(raw)
        if not text:
            continue
        limit = MAX_QUESTION_CHARS if key == "question" else MAX_EVIDENCE_CHARS
        if len(text) > limit:
            problems.append(f"{key}-too-long")
            continue
        present.add(key)

    target = severity or rubric_severity
    if target is not None:
        problems.extend(
            f"missing-{key}" for key in REQUIRED_EVIDENCE[target] if key not in present
        )

    valid = not problems
    return SeverityAssessment(
        severity=severity if valid else None,
        impact_class=impact_class if valid else None,
        rubric_severity=rubric_severity,
        valid=valid,
        problems=tuple(dict.fromkeys(problems)),
        evidence_hash=evidence_fingerprint(finding) if valid else "",
    )


def assess_issue(issue: Mapping[str, Any]) -> SeverityAssessment:
    """Assess a published issue dict, which names its location relevant_file/start_line."""
    def _line(key: str) -> int | None:
        value = issue.get(key)
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.strip().isdigit():
            return int(value.strip())
        return None

    source: dict[str, Any] = {
        "path": issue.get("relevant_file") if isinstance(issue.get("relevant_file"), str) else issue.get("path"),
        "line_start": _line("start_line") if "start_line" in issue else _line("line_start"),
        "line_end": _line("end_line") if "end_line" in issue else _line("line_end"),
        "anchor_symbol": issue.get("anchor_symbol"),
        "anchor_rule": issue.get("anchor_rule"),
        "anchor_cause": issue.get("anchor_cause"),
        "existing_code": issue.get("existing_code"),
    }
    for key in ("severity", "impact_class", *EVIDENCE_RECORD_FIELDS):
        if key in issue:
            source[key] = issue.get(key)
    return assess_finding(source)


def assess_object(finding: Any) -> SeverityAssessment:
    """Assess a Finding-like object or a mapping with the rubric field names."""
    if isinstance(finding, Mapping):
        return assess_finding(finding)
    return assess_finding({
        key: getattr(finding, key, None)
        for key in ("path", "line_start", "line_end", "anchor_symbol", "anchor_rule", "anchor_cause",
                    "existing_code", "severity", "impact_class", "impact_expected", "impact_trigger",
                    "impact_observed", "impact_check", "question")
    })


def impact_evidence_lines(source: Mapping[str, Any], assessment: SeverityAssessment) -> list[str]:
    """Render the finding's impact evidence (or its S5 question) as plain text lines.

    Model text is treated as data only: it is displayed, never executed.
    """
    def text(key: str) -> str:
        value = source.get(key) if isinstance(source, Mapping) else getattr(source, key, None)
        return " ".join(value.split()) if isinstance(value, str) else ""

    lines = []
    if assessment.severity == "S5":
        question = text("question")
        observed = text("impact_observed")
        if question:
            lines.append(f"**Question:** {question}")
        if observed:
            lines.append(f"**Missing:** {observed}")
    else:
        for key, label in (
            ("impact_expected", "Expected"),
            ("impact_trigger", "Trigger"),
            ("impact_observed", "Observed"),
            ("impact_check", "Check"),
        ):
            value = text(key)
            if value:
                lines.append(f"**{label}:** {value}")
    return lines


def compare_severity(previous: str, current: str) -> str:
    """Return 'same', 'upgrade' (current is more severe) or 'downgrade' (less severe)."""
    previous_rank = SEVERITY_RANK[previous]
    current_rank = SEVERITY_RANK[current]
    if current_rank < previous_rank:
        return "upgrade"
    if current_rank > previous_rank:
        return "downgrade"
    return "same"


@dataclass(frozen=True)
class FindingGate:
    """Findings portion of the final merge verdict, derived from reconciled state."""

    decision: str  # "clear" | "needs_review" | "changes_required"
    blocking_ids: tuple[str, ...] = ()
    question_ids: tuple[str, ...] = ()
    invalid_ids: tuple[str, ...] = ()
    open_ids: tuple[str, ...] = ()
    incomplete: bool = False
    reason: str = ""

    @property
    def allowed(self) -> bool:
        return self.decision == "clear" and not self.incomplete


def evaluate_finding_gate(state: Mapping[str, Any] | None, *, incomplete: bool = False,
                          blocking_ids: tuple[str, ...] | list[str] | None = None) -> FindingGate:
    """Classify the reconciled finding state for the verdict and the approval gate.

    - clear: no ACTIVE finding and the reconciliation is not incomplete.
    - needs_review: an open S5 question, or an ACTIVE finding whose severity evidence is
      missing/invalid (held for adjudication), or an incomplete reconciliation. Approval stops.
    - changes_required: an ACTIVE S1-S4 finding with valid severity evidence. Approval stops.
    """
    active = [
        finding for finding in (state or {}).get("findings", [])
        if isinstance(finding, Mapping) and finding.get("state") == "ACTIVE"
    ]
    open_ids = tuple(sorted(str(finding.get("finding_id") or "") for finding in active))
    severities: dict[str, str] = {}
    blocking: list[str] = []
    questions: list[str] = []
    invalid: list[str] = []
    for finding in active:
        finding_id = str(finding.get("finding_id") or "")
        assessment = assess_finding(finding)
        if not assessment.valid:
            invalid.append(finding_id)
            continue
        severities[finding_id] = assessment.severity or ""
        if assessment.severity == "S5":
            questions.append(finding_id)
        elif assessment.severity:
            blocking.append(finding_id)
    if blocking_ids is not None:
        for finding_id in blocking_ids:
            if finding_id not in blocking and finding_id in open_ids:
                blocking.append(finding_id)

    if blocking:
        return FindingGate(
            decision="changes_required",
            blocking_ids=tuple(sorted(blocking)),
            question_ids=tuple(sorted(questions)),
            invalid_ids=tuple(sorted(invalid)),
            open_ids=open_ids,
            incomplete=bool(incomplete),
            reason=f"{len(blocking)} unresolved finding(s) with valid S1-S4 severity",
        )
    if invalid:
        return FindingGate(
            decision="needs_review",
            question_ids=tuple(sorted(questions)),
            invalid_ids=tuple(sorted(invalid)),
            open_ids=open_ids,
            incomplete=bool(incomplete),
            reason=f"{len(invalid)} unresolved finding(s) without valid severity evidence",
        )
    if questions:
        return FindingGate(
            decision="needs_review",
            question_ids=tuple(sorted(questions)),
            open_ids=open_ids,
            incomplete=bool(incomplete),
            reason=f"{len(questions)} open S5 question(s)",
        )
    if incomplete:
        return FindingGate(
            decision="needs_review",
            open_ids=open_ids,
            incomplete=True,
            reason="finding reconciliation is incomplete",
        )
    return FindingGate(decision="clear", open_ids=open_ids, reason="no unresolved findings")


def describe_gate(gate: FindingGate) -> str:
    """Short human-readable detail for the merge recommendation check row."""
    if gate.decision == "clear":
        return "no unresolved findings"
    parts = []
    if gate.blocking_ids:
        parts.append(f"{len(gate.blocking_ids)} unresolved S1-S4 finding(s)")
    if gate.question_ids:
        parts.append(f"{len(gate.question_ids)} open S5 question(s)")
    if gate.invalid_ids:
        parts.append(f"{len(gate.invalid_ids)} finding(s) without valid severity evidence")
    if gate.incomplete:
        parts.append("incomplete reconciliation")
    return "; ".join(parts) or gate.reason
