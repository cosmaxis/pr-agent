"""Deterministic S1-S5 severity rubric and impact-evidence validation (CX-35)."""

import os
import subprocess

import pytest

from pr_agent.algo.finding_severity import (
    EVIDENCE_FIELDS,
    MAX_EVIDENCE_CHARS,
    SEVERITY_BY_IMPACT_CLASS,
    assess_finding,
    assess_issue,
    compare_severity,
    describe_gate,
    evaluate_finding_gate,
    evidence_fingerprint,
    normalize_impact_class,
    normalize_severity,
)


def _evidence(severity="S2", impact_class="customer-impact", **overrides):
    finding = {
        "path": "app.py",
        "line_start": 12,
        "line_end": 14,
        "anchor_symbol": "read_cache",
        "anchor_rule": "missing-default",
        "anchor_cause": "cache miss returns None",
        "severity": severity,
        "impact_class": impact_class,
        "impact_expected": "A cache miss returns the caller's default.",
        "impact_trigger": "A missing key reaches read_cache.",
        "impact_observed": "The caller receives None and fails.",
        "impact_check": "Run the missing-key call and format the result.",
    }
    if severity == "S5":
        finding["question"] = "Should a missing key fall back to the caller default?"
    finding.update(overrides)
    return finding


_DEFAULT_CLASS = {
    "S1": "outage",
    "S2": "customer-impact",
    "S3": "limitation-workaround",
    "S4": "minor-polish",
    "S5": "scope-question",
}


def _record(severity, finding_id="f1", state="ACTIVE", **claim):
    if severity is None:
        return {"finding_id": finding_id, "state": state, "path": "app.py", "body": "x"}
    return {
        "finding_id": finding_id,
        "state": state,
        "path": "app.py",
        "body": "x",
        **_evidence(severity=severity, impact_class=_DEFAULT_CLASS[severity], **claim),
    }


@pytest.mark.parametrize("impact_class,severity", sorted(SEVERITY_BY_IMPACT_CLASS.items()))
def test_rubric_maps_each_impact_class_to_its_severity(impact_class, severity):
    finding = _evidence(severity=severity, impact_class=impact_class)
    if severity == "S5":
        finding.pop("impact_expected", None)
        finding.pop("impact_trigger", None)
        finding.pop("impact_check", None)
    assessment = assess_finding(finding)
    assert assessment.valid is True
    assert assessment.severity == severity
    assert assessment.impact_class == impact_class
    assert assessment.rubric_severity == severity
    assert assessment.problems == ()


def test_s1_to_s5_boundary_classes_are_distinct():
    assert SEVERITY_BY_IMPACT_CLASS["release-safeguard"] == "S1"
    assert SEVERITY_BY_IMPACT_CLASS["security"] == "S1"
    assert SEVERITY_BY_IMPACT_CLASS["core-journey"] == "S2"
    assert SEVERITY_BY_IMPACT_CLASS["limitation-workaround"] == "S3"
    assert SEVERITY_BY_IMPACT_CLASS["minor-polish"] == "S4"
    assert SEVERITY_BY_IMPACT_CLASS["missing-evidence"] == "S5"
    assert SEVERITY_BY_IMPACT_CLASS["scope-question"] == "S5"


@pytest.mark.parametrize(
    "severity,impact_class,expected",
    [
        ("S1", "outage", True),
        ("S1", "data-loss", True),
        ("S1", "security", True),
        ("S1", "release-safeguard", True),
        ("S1", "customer-impact", False),
        ("S2", "customer-impact", True),
        ("S2", "core-journey", True),
        ("S2", "outage", False),
        ("S3", "limitation-workaround", True),
        ("S3", "minor-polish", False),
        ("S4", "minor-polish", True),
        ("S4", "limitation-workaround", False),
        ("S5", "missing-evidence", True),
        ("S5", "scope-question", True),
        ("S5", "minor-polish", False),
        ("S2", "minor-polish", False),
    ],
)
def test_declared_severity_must_match_the_impact_class(severity, impact_class, expected):
    finding = _evidence(severity=severity, impact_class=impact_class)
    if severity == "S5":
        for key in EVIDENCE_FIELDS:
            finding.pop(key, None)
    assessment = assess_finding(finding)
    assert assessment.valid is expected
    if not expected:
        assert "severity-evidence-mismatch" in assessment.problems
        assert assessment.severity is None


def test_s1_critical_requires_all_four_evidence_fields():
    for field in EVIDENCE_FIELDS:
        finding = _evidence(severity="S1", impact_class="security")
        finding.pop(field)
        assessment = assess_finding(finding)
        assert assessment.valid is False
        assert f"missing-{field}" in assessment.problems


def test_s5_question_requires_the_explicit_question_field():
    finding = _evidence(severity="S5", impact_class="missing-evidence")
    finding.pop("question")
    for key in EVIDENCE_FIELDS:
        finding.pop(key, None)
    assessment = assess_finding(finding)
    assert assessment.valid is False
    assert "missing-question" in assessment.problems

    finding["question"] = "Does the missing key need a default?"
    assessment = assess_finding(finding)
    assert assessment.valid is True
    assert assessment.severity == "S5"


def test_missing_evidence_is_never_coerced_to_s5():
    # No severity, no class, no evidence: invalid, never a valid S5 question.
    assessment = assess_finding({"path": "app.py", "line_start": 3})
    assert assessment.valid is False
    assert assessment.severity is None
    assert "missing-severity" in assessment.problems
    assert "missing-impact-class" in assessment.problems

    # An S2 claim with empty evidence is invalid, not S5.
    empty = _evidence(severity="S2", impact_class="customer-impact")
    for key in EVIDENCE_FIELDS:
        empty[key] = "   "
    assessment = assess_finding(empty)
    assert assessment.valid is False
    assert assessment.severity is None
    assert any(problem.startswith("missing-impact_") for problem in assessment.problems)

    # S5 without the explicit question field is invalid, not silently S5.
    questionless = _evidence(severity="S5", impact_class="scope-question")
    questionless.pop("question")
    for key in EVIDENCE_FIELDS:
        questionless.pop(key, None)
    assert assess_finding(questionless).valid is False


def test_unknown_severity_or_class_is_invalid_not_guessed():
    assert assess_finding(_evidence(severity="Critical", impact_class="security")).valid is False
    assert assess_finding(_evidence(severity="S1", impact_class="blocker")).valid is False
    assert normalize_severity("s1") == "S1"
    assert normalize_severity("S1 Critical") is None
    assert normalize_severity("S6") is None
    assert normalize_severity(None) is None
    assert normalize_impact_class("Data-Loss") == "data-loss"
    assert normalize_impact_class("data_loss") is None
    assert normalize_impact_class("") is None


def test_evidence_fields_must_be_bounded_text():
    too_long = _evidence(impact_observed="x" * (MAX_EVIDENCE_CHARS + 1))
    assessment = assess_finding(too_long)
    assert assessment.valid is False
    assert "impact_observed-too-long" in assessment.problems

    not_text = _evidence(impact_trigger=["missing key"])
    assessment = assess_finding(not_text)
    assert assessment.valid is False
    assert "impact_trigger-not-text" in assessment.problems

    just_fits = _evidence(impact_observed="x" * MAX_EVIDENCE_CHARS)
    assert assess_finding(just_fits).valid is True


def test_source_location_is_required():
    finding = _evidence()
    finding["path"] = ""
    assessment = assess_finding(finding)
    assert assessment.valid is False
    assert "missing-source-location" in assessment.problems

    no_lines_no_symbol = _evidence()
    no_lines_no_symbol.pop("line_start")
    no_lines_no_symbol.pop("line_end")
    no_lines_no_symbol.pop("anchor_symbol")
    assert "missing-source-location" in assess_finding(no_lines_no_symbol).problems

    symbol_only = _evidence()
    symbol_only.pop("line_start")
    symbol_only.pop("line_end")
    assert assess_finding(symbol_only).valid is True


def test_confidence_and_pr_risk_level_never_change_severity():
    base = _evidence(severity="S3", impact_class="limitation-workaround")
    assessed = assess_finding(base)
    for confidence in (None, 1, 5, 10):
        for risk_level in ("low", None, "medium", "high"):
            variant = {**base, "confidence": confidence, "risk_level": risk_level}
            assert assess_finding(variant) == assessed
    # A high PR risk does not raise a finding's severity; low risk does not lower it.
    assert assess_finding({**base, "risk_level": "high"}).severity == "S3"


def test_evidence_fingerprint_ignores_wording_and_claims_but_tracks_source_facts():
    base = _evidence(severity="S2", impact_class="customer-impact", existing_code="return cache.get(key)")
    original = evidence_fingerprint(base)

    reworded = {
        **base,
        "body": "Completely different prose wording.",
        "impact_expected": "Different wording of the expected behavior.",
        "impact_observed": "Reworded observed impact.",
        "confidence": 3,
        "risk_level": "high",
        "severity": "S4",
        "impact_class": "minor-polish",
    }
    assert evidence_fingerprint(reworded) == original

    changed_quote = {**base, "existing_code": "return cache.get(key, default)"}
    assert evidence_fingerprint(changed_quote) != original
    changed_range = {**base, "line_start": 20, "line_end": 22}
    assert evidence_fingerprint(changed_range) != original
    changed_anchor = {**base, "anchor_symbol": "load_cache"}
    assert evidence_fingerprint(changed_anchor) != original


def test_compare_severity_directions():
    assert compare_severity("S2", "S2") == "same"
    assert compare_severity("S3", "S2") == "upgrade"
    assert compare_severity("S2", "S3") == "downgrade"
    assert compare_severity("S4", "S1") == "upgrade"
    assert compare_severity("S1", "S5") == "downgrade"


def test_assess_issue_maps_published_issue_field_names():
    issue = {
        "relevant_file": "app.py",
        "start_line": 12,
        "end_line": 14,
        "issue_header": "Possible Bug",
        "issue_content": "A cache miss returns None.",
        "severity": "S2",
        "impact_class": "customer-impact",
        "impact_expected": "Return the default.",
        "impact_trigger": "Missing key.",
        "impact_observed": "None reaches the caller.",
        "impact_check": "Call read_cache with a missing key.",
    }
    assessment = assess_issue(issue)
    assert assessment.valid is True
    assert assessment.severity == "S2"
    assert assessment.label == "S2 High"
    issue["start_line"] = "12"
    assert assess_issue(issue).valid is True


def test_gate_only_clear_passes_and_classifies_each_state():
    assert evaluate_finding_gate({"findings": []}).decision == "clear"
    assert evaluate_finding_gate({"findings": []}).allowed is True

    resolved = {"findings": [_record("S1", state="RESOLVED")]}
    assert evaluate_finding_gate(resolved).decision == "clear"

    for severity in ("S1", "S2", "S3", "S4"):
        gate = evaluate_finding_gate({"findings": [_record(severity)]})
        assert gate.decision == "changes_required"
        assert gate.allowed is False
        assert gate.blocking_ids == ("f1",)

    question = evaluate_finding_gate({"findings": [_record("S5")]})
    assert question.decision == "needs_review"
    assert question.allowed is False
    assert question.question_ids == ("f1",)

    legacy_active = evaluate_finding_gate({"findings": [_record(None)]})
    assert legacy_active.decision == "needs_review"
    assert legacy_active.allowed is False
    assert legacy_active.invalid_ids == ("f1",)

    incomplete = evaluate_finding_gate({"findings": [_record("S3")]}, incomplete=True)
    assert incomplete.decision == "changes_required"
    assert incomplete.allowed is False
    assert incomplete.incomplete is True

    empty_incomplete = evaluate_finding_gate({"findings": []}, incomplete=True)
    assert empty_incomplete.decision == "needs_review"
    assert empty_incomplete.allowed is False
    assert describe_gate(empty_incomplete)


def test_model_check_text_is_never_executed(monkeypatch):
    calls = []

    def _boom(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("model-provided check text must never be executed")

    monkeypatch.setattr(subprocess, "run", _boom)
    monkeypatch.setattr(subprocess, "Popen", _boom)
    monkeypatch.setattr(os, "system", _boom)
    marker = "pytest-check-text-must-not-run"
    finding = _evidence(
        severity="S2",
        impact_class="customer-impact",
        impact_check=f"$(touch {marker}); `touch {marker}`; subprocess.run('touch {marker}')",
        existing_code=f"evil = '{marker}'",
    )
    assessment = assess_finding(finding)
    assert assessment.valid is True
    # The check text stays a plain string on the assessment and the record.
    assert "touch" in finding["impact_check"]
    assert calls == []


def test_output_model_accepts_severity_fields_and_rejects_unknown_code():
    from pydantic import ValidationError

    from pr_agent.algo.output_models import PRReview

    review = {
        "review": {
            "key_issues_to_review": [{
                "relevant_file": "app.py",
                "issue_header": "Possible Bug",
                "issue_content": "A cache miss returns None.",
                "start_line": 12,
                "end_line": 14,
                "severity": "S2",
                "impact_class": "customer-impact",
                "impact_expected": "Return the default.",
                "impact_trigger": "Missing key.",
                "impact_observed": "None reaches the caller.",
                "impact_check": "Call read_cache with a missing key.",
            }]
        }
    }
    validated = PRReview.model_validate(review)
    issue = validated.review.key_issues_to_review[0]
    assert issue.severity == "S2"
    assert issue.impact_check == "Call read_cache with a missing key."

    bad_issue = {**review["review"]["key_issues_to_review"][0], "severity": "Critical"}
    bad = {"review": {"key_issues_to_review": [bad_issue]}}
    with pytest.raises(ValidationError):
        PRReview.model_validate(bad)


def test_finding_from_review_issue_carries_severity_and_evidence():
    from pr_agent.algo.findings import Finding

    issue = {
        "relevant_file": "app.py",
        "issue_header": "Possible Bug",
        "issue_content": "A cache miss returns None.",
        "start_line": 12,
        "end_line": 14,
        "severity": "s2",
        "impact_class": "customer-impact",
        "impact_expected": "Return the default.",
        "impact_trigger": "Missing key.",
        "impact_observed": "None reaches the caller.",
        "impact_check": "Call read_cache with a missing key.",
    }
    finding = Finding.from_review_issue(issue)
    assert finding.severity == "s2"
    assert finding.impact_class == "customer-impact"
    assert finding.impact_check == "Call read_cache with a missing key."
    assessment = assess_finding({
        "path": finding.path, "line_start": finding.line_start, "line_end": finding.line_end,
        "anchor_symbol": finding.anchor_symbol, "existing_code": finding.existing_code,
        "severity": finding.severity, "impact_class": finding.impact_class,
        "impact_expected": finding.impact_expected, "impact_trigger": finding.impact_trigger,
        "impact_observed": finding.impact_observed, "impact_check": finding.impact_check,
        "question": finding.question,
    })
    assert assessment.valid is True
    assert assessment.label == "S2 High"


def test_inline_key_issue_comment_carries_severity_and_evidence():
    from types import SimpleNamespace

    from pr_agent.algo.findings import Finding
    from pr_agent.commands.pr_reviewer import PRReviewer

    issue = {
        "relevant_file": "app.py",
        "issue_header": "Possible Bug",
        "issue_content": "A cache miss returns None.",
        "start_line": 5,
        "end_line": 5,
        "severity": "S2",
        "impact_class": "customer-impact",
        "impact_expected": "Return the default.",
        "impact_trigger": "Missing key.",
        "impact_observed": "None reaches the caller.",
        "impact_check": "Call read_cache with a missing key.",
    }
    finding = Finding.from_review_issue(issue)
    files = {"app.py": SimpleNamespace(filename="app.py", head_file="\n".join(str(i) for i in range(1, 20)))}
    comment = PRReviewer.__new__(PRReviewer)._build_key_issue_comment(finding, files)
    assert comment is not None
    assert "[S2 High]" in comment["body"]
    assert "**Expected:** Return the default." in comment["body"]
    assert "**Check:** Call read_cache with a missing key." in comment["body"]
