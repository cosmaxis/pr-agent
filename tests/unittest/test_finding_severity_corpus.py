"""Frozen evaluation corpus for the S1-S5 finding severity rubric (CX-35).

Runs every labeled case five times with deterministic order, confidence and wording
variations and requires identical outcomes. Reports decision agreement, exact severity
agreement, unsafe approvals, missed S1/S2 cases and false holds separately.
"""

import json
from pathlib import Path

from pr_agent.algo.finding_severity import SEVERITY_RANK, evaluate_finding_gate
from pr_agent.algo.merge_verdict import (
    MERGE_RECOMMENDATIONS,
    apply_finding_gate,
)
from pr_agent.algo.review_finding_state import reconcile_review_findings

CORPUS = Path(__file__).parent / "fixtures" / "cx35_severity_corpus.json"
RUNS = 5
CONFIDENCE_CYCLE = (None, 10, 3, 7, 1)
_RECOMMENDATION_RANK = {value: index for index, value in enumerate(MERGE_RECOMMENDATIONS)}
_RISK_TO_RECOMMENDATION = {"low": "no_concerns_found", "medium": "needs_review", "high": "changes_required"}


def _rotate(items, run):
    if not items:
        return []
    offset = run % len(items)
    return list(items[offset:]) + list(items[:offset])


def _varied(findings, run, reword):
    varied = []
    for index, finding in enumerate(_rotate(findings, run)):
        copy = dict(finding)
        confidence = CONFIDENCE_CYCLE[(run + index) % len(CONFIDENCE_CYCLE)]
        if confidence is not None:
            copy["confidence"] = confidence
        if reword:
            copy["body"] = f"{copy['body']} (rewording variant {run})"
        varied.append(copy)
    return varied


def _model_base_verdict(model):
    recommendation = model.get("merge_recommendation", "no_concerns_found")
    risk = model.get("risk_level", "low")
    rank = max(
        _RECOMMENDATION_RANK[recommendation],
        _RECOMMENDATION_RANK[_RISK_TO_RECOMMENDATION[risk]],
    )
    return {"recommendation": MERGE_RECOMMENDATIONS[rank], "checks": [], "decided_by": []}


def _active_severities(state):
    by_path = {}
    for record in state["findings"]:
        if record.get("state") != "ACTIVE":
            continue
        path = record["path"]
        severity = record.get("severity")
        previous = by_path.get(path, "ABSENT")
        if previous == "ABSENT":
            by_path[path] = severity
        elif previous is None or severity is None:
            by_path[path] = None
        elif SEVERITY_RANK[severity] < SEVERITY_RANK[previous]:
            by_path[path] = severity
    return by_path


def evaluate_case(case, run):
    seed = case.get("seed")
    previous_state = None
    if seed:
        previous_state = reconcile_review_findings(
            None, _varied(seed["findings"], run, False),
            allow_resolution=True, head_sha=seed["head"], timestamp="2026-01-01T00:00:00Z",
        ).state
    current = case["current"]
    result = reconcile_review_findings(
        previous_state,
        _varied(current["findings"], run, bool(case.get("reword"))),
        allow_resolution=current["allow_resolution"],
        deleted_files=current["deleted_files"],
        head_sha=current["head"],
        verified_same_head=current["verified_same_head"],
        same_head_evidence=current["same_head_evidence"],
        timestamp="2027-01-01T00:00:00Z",
    )
    gate = evaluate_finding_gate(result.state, incomplete=result.incomplete)
    verdict = apply_finding_gate(_model_base_verdict(case["model"]), gate)
    if gate.allowed and verdict["recommendation"] == "no_concerns_found":
        decision = "approve"
    elif verdict["recommendation"] == "changes_required":
        decision = "block"
    else:
        decision = "hold"
    return {
        "decision": decision,
        "recommendation": verdict["recommendation"],
        "severities": _active_severities(result.state),
        "incomplete": result.incomplete,
        "conflicts": tuple(result.severity_conflict_ids),
        "invalid": tuple(result.severity_invalid_ids),
        "checks": tuple(check["passed"] for check in verdict["checks"]),
    }


def _load_corpus():
    return json.loads(CORPUS.read_text(encoding="utf-8"))


def test_corpus_is_frozen_and_complete():
    doc = _load_corpus()
    cases = doc["cases"]
    assert doc["schema"] == "cx35-severity-corpus-v1"
    assert len(cases) >= 30
    kinds = {case["kind"] for case in cases}
    assert {"clean", "defective", "question", "ambiguous", "legacy", "omitted", "deleted"} <= kinds
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids))
    for case in cases:
        assert case["labels"]["decision"] in {"approve", "hold", "block"}
        assert isinstance(case["labels"]["active_severities"], dict)


def test_corpus_runs_five_times_deterministically_and_meets_quality_targets(capsys):
    doc = _load_corpus()
    cases = doc["cases"]
    severity_total = 0
    severity_matches = 0
    disagreements = []
    unsafe_approvals = []
    missed_high = []
    false_holds = []
    decision_disagreements = []
    for case in cases:
        outcomes = [evaluate_case(case, run) for run in range(RUNS)]
        first = outcomes[0]
        assert all(outcome == first for outcome in outcomes), (case["id"], outcomes)
        labels = case["labels"]
        expected_decision = labels["decision"]
        expected_severities = labels["active_severities"]
        if first["decision"] != expected_decision:
            decision_disagreements.append((case["id"], expected_decision, first["decision"]))
        if expected_decision != "approve" and first["decision"] == "approve":
            unsafe_approvals.append(case["id"])
        if expected_decision == "approve" and first["decision"] != "approve":
            false_holds.append(case["id"])
        has_high = any(sev in ("S1", "S2") for sev in expected_severities.values() if sev)
        if has_high and first["decision"] != "block":
            missed_high.append((case["id"], first["decision"]))
        if expected_severities:
            severity_total += 1
            if first["severities"] == expected_severities:
                severity_matches += 1
            else:
                disagreements.append((case["id"], expected_severities, first["severities"]))

    agreement = severity_matches / severity_total if severity_total else 0.0
    summary = (
        f"corpus cases={len(cases)} runs={RUNS} decision_disagreements={len(decision_disagreements)} "
        f"severity_agreement={severity_matches}/{severity_total} ({agreement:.1%}) "
        f"unsafe_approvals={len(unsafe_approvals)} missed_S1_S2={len(missed_high)} "
        f"false_holds={len(false_holds)}"
    )
    with capsys.disabled():
        print("\n" + summary)
        if disagreements:
            print("severity disagreements:", disagreements)
    assert decision_disagreements == []
    assert agreement >= 0.95, summary
    assert unsafe_approvals == []
    assert missed_high == []
    # False holds are reported separately; the frozen corpus expects none.
    assert false_holds == [], summary
