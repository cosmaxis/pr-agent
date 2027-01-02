"""S1-S5 severity persistence, migration, stability and reconciled verdict (CX-35)."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from pr_agent.algo.finding_severity import (
    evaluate_finding_gate,
    evidence_fingerprint,
)
from pr_agent.algo.merge_verdict import apply_finding_gate
from pr_agent.algo.review_finding_state import (
    parse_review_state,
    reconcile_review_findings,
    serialize_review_state,
)
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings

CLASS_FOR = {
    "S1": "outage",
    "S2": "customer-impact",
    "S3": "limitation-workaround",
    "S4": "minor-polish",
    "S5": "scope-question",
}


def _valid(**overrides):
    finding = {
        "path": "app.py",
        "body": "A cache miss returns None to the caller.",
        "line_start": 12,
        "line_end": 14,
        "anchor_symbol": "read_cache",
        "anchor_rule": "missing-default",
        "anchor_cause": "cache miss returns None",
        "existing_code": "return cache.get(key)",
        "severity": "S2",
        "impact_class": "customer-impact",
        "impact_expected": "A missing key returns the caller's default.",
        "impact_trigger": "A missing key reaches read_cache.",
        "impact_observed": "The caller formats None and fails.",
        "impact_check": "Call read_cache with a missing key and format the result.",
    }
    finding.update(overrides)
    return finding


def _claim(severity, **overrides):
    base = _valid(severity=severity, impact_class=CLASS_FOR[severity])
    if severity == "S5":
        base["question"] = "Should a missing key return the default?"
    base.update(overrides)
    return base


def _legacy(**overrides):
    finding = {key: value for key, value in _valid().items() if not key.startswith("impact_")}
    for key in ("severity", "impact_class", "impact_expected", "impact_trigger",
                "impact_observed", "impact_check", "question"):
        finding.pop(key, None)
    finding.update(overrides)
    return finding


def _state(previous=None, findings=(), head="head-1", allow_resolution=True):
    return reconcile_review_findings(
        previous, list(findings), allow_resolution=allow_resolution,
        head_sha=head, timestamp="2026-01-01T00:00:00Z",
    )


def test_valid_finding_persists_severity_and_evidence_through_the_marker():
    result = _state(findings=[_valid()])
    record = result.state["findings"][0]
    assert result.incomplete is False
    assert record["severity"] == "S2"
    assert record["impact_class"] == "customer-impact"
    assert record["impact_expected"] == "A missing key returns the caller's default."
    assert record["severity_evidence_hash"] == evidence_fingerprint(record)
    parsed = parse_review_state(serialize_review_state(result.state))
    assert parsed.valid is True
    assert parsed.state["findings"][0]["severity"] == "S2"


def test_first_run_invalid_evidence_is_active_without_severity_and_holds():
    result = _state(findings=[_valid(impact_check="")])
    record = result.state["findings"][0]
    assert record["state"] == "ACTIVE"
    assert "severity" not in record
    assert result.incomplete is True
    assert result.severity_invalid_ids == (record["finding_id"],)
    assert result.state["last_run"]["severity_invalid"] == [record["finding_id"]]
    observation = record["severity_observations"][-1]
    assert observation["disposition"] == "conflict"
    assert "missing-impact_check" in observation["problems"]
    gate = evaluate_finding_gate(result.state, incomplete=result.incomplete)
    assert gate.decision == "needs_review"
    assert gate.allowed is False
    assert gate.invalid_ids == (record["finding_id"],)


def test_s5_question_is_valid_and_holds_approval():
    result = _state(findings=[_claim("S5")])
    record = result.state["findings"][0]
    assert record["severity"] == "S5"
    assert record["question"] == "Should a missing key return the default?"
    assert result.incomplete is False
    gate = evaluate_finding_gate(result.state, incomplete=result.incomplete)
    assert gate.decision == "needs_review"
    assert gate.question_ids == (record["finding_id"],)
    assert gate.allowed is False


def test_missing_severity_claim_is_not_s5_and_holds():
    result = _state(findings=[_legacy()])
    record = result.state["findings"][0]
    assert record["state"] == "ACTIVE"
    assert "severity" not in record
    gate = evaluate_finding_gate(result.state, incomplete=result.incomplete)
    assert gate.decision == "needs_review"
    assert gate.allowed is False


@pytest.mark.parametrize(
    "mutate",
    [
        lambda record: record.update({"severity": "S1"}),
        lambda record: record.update({"severity": "S9"}),
        lambda record: record.update({"impact_class": "blocker"}),
        lambda record: record.pop("impact_check"),
        lambda record: record.update({"impact_observed": "x" * 601}),
        lambda record: record.update({"severity_evidence_hash": "0000000000000000"}),
        lambda record: record.update({"severity_observations": "not-a-list"}),
        lambda record: record.update({"severity_observations": [{"disposition": "weird", "observed_at": "t"}]}),
        lambda record: record.update(
            {"severity_observations": [{"disposition": "conflict", "observed_at": "t"}] * 11}
        ),
    ],
)
def test_state_validator_rejects_inconsistent_or_oversized_severity_data(mutate):
    state = _state(findings=[_valid()]).state
    mutate(state["findings"][0])
    with pytest.raises(ValueError, match="Invalid review finding state"):
        serialize_review_state(state)


def test_incompatible_schema_version_marker_fails_closed():
    state = _state(findings=[_valid()]).state
    state["schema_version"] = 2
    marker = '<!-- pr-agent-review-state:v1\n' + __import__("json").dumps(state) + '\n-->'
    parsed = parse_review_state(marker)
    assert parsed.present is True
    assert parsed.valid is False


def test_legacy_active_marker_holds_until_valid_evidence_migrates_it():
    legacy_state = _state(findings=[_legacy()]).state
    record = legacy_state["findings"][0]
    assert "severity" not in record
    assert parse_review_state(serialize_review_state(legacy_state)).valid is True
    # Legacy active finding without a severity fails closed.
    legacy_gate = evaluate_finding_gate(legacy_state)
    assert legacy_gate.decision == "needs_review"
    assert legacy_gate.allowed is False

    migrated = _state(previous=legacy_state, findings=[_valid()], head="head-2")
    record = migrated.state["findings"][0]
    assert migrated.severity_migrated_ids == (record["finding_id"],)
    assert record["severity"] == "S2"
    assert migrated.incomplete is False
    assert record["severity_observations"][-1]["disposition"] == "migrated"
    gate = evaluate_finding_gate(migrated.state, incomplete=migrated.incomplete)
    assert gate.decision == "changes_required"
    assert gate.allowed is False
    # Resolving on a later head clears the gate after migration.
    fixed = _state(previous=migrated.state, findings=[], head="head-3")
    assert record["finding_id"] in fixed.resolved_ids
    assert evaluate_finding_gate(fixed.state, incomplete=fixed.incomplete).allowed is True


def test_same_severity_survives_rewording_confidence_and_model_change():
    first = _state(findings=[_valid()], head="head-1")
    reworded = _valid(
        body="The cache lookup hands None back when the key is absent.",
        impact_expected="Reworded expected behavior.",
        impact_trigger="Reworded trigger.",
        impact_observed="Reworded observed impact.",
        impact_check="Reworded check.",
        confidence=2,
        risk_level="high",
    )
    second = _state(previous=first.state, findings=[reworded], head="head-2")
    record = second.state["findings"][0]
    assert second.severity_conflict_ids == ()
    assert second.severity_upgraded_ids == ()
    assert second.incomplete is False
    assert record["severity"] == "S2"
    # Same severity with a different class that maps to the same severity is not reclassification.
    same_level = _claim("S2", impact_class="core-journey")
    third = _state(previous=second.state, findings=[same_level], head="head-3")
    assert third.severity_conflict_ids == ()
    assert third.incomplete is False
    assert third.state["findings"][0]["severity"] == "S2"


@pytest.mark.parametrize(
    "severity,impact_class",
    [("S1", "outage"), ("S3", "limitation-workaround"), ("S4", "minor-polish")],
)
def test_reclassification_of_unchanged_evidence_in_either_direction_is_refused_and_holds(
    severity, impact_class
):
    first = _state(findings=[_valid()], head="head-1")
    accepted = first.state["findings"][0]
    assert accepted["severity"] == "S2"

    second = _state(
        previous=first.state,
        findings=[_valid(severity=severity, impact_class=impact_class)],
        head="head-2",
    )
    record = second.state["findings"][0]
    assert record["finding_id"] == accepted["finding_id"]
    # Unchanged source facts: the accepted severity is preserved, never upgraded or downgraded.
    assert record["severity"] == "S2"
    assert record["severity_evidence_hash"] == accepted["severity_evidence_hash"]
    assert second.severity_conflict_ids == (record["finding_id"],)
    assert second.severity_upgraded_ids == ()
    assert second.incomplete is True
    assert second.state["last_run"]["severity_conflicts"] == [record["finding_id"]]
    assert record["severity_observations"][-1]["disposition"] == "conflict"
    assert record["severity_observations"][-1]["severity"] == severity
    gate = evaluate_finding_gate(second.state, incomplete=second.incomplete)
    assert gate.allowed is False

    # Same evidence again with the accepted severity: identical disposition, no conflict.
    replay = _state(previous=first.state, findings=[_valid()], head="head-2")
    assert replay.severity_conflict_ids == ()
    assert replay.incomplete is False
    assert replay.state["findings"][0]["severity"] == "S2"


def test_upgrade_is_adopted_only_on_materially_changed_evidence():
    first = _state(findings=[_claim("S4", impact_class="minor-polish")], head="head-1")
    stronger_evidence = _claim(
        "S2",
        impact_class="customer-impact",
        existing_code="return cache.get(key)  # missing key returns None",
    )
    second = _state(previous=first.state, findings=[stronger_evidence], head="head-2")
    record = second.state["findings"][0]
    assert record["severity"] == "S2"
    assert record["severity_evidence_hash"] != first.state["findings"][0]["severity_evidence_hash"]
    assert second.severity_upgraded_ids == (record["finding_id"],)
    assert second.severity_conflict_ids == ()
    assert second.incomplete is False
    assert record["severity_observations"][-1]["disposition"] == "upgrade"


def test_downgrade_is_refused_even_with_changed_evidence():
    first = _state(findings=[_claim("S1", impact_class="security")], head="head-1")
    changed = _claim(
        "S3",
        impact_class="limitation-workaround",
        existing_code="return cache.get(key)  # changed quote",
    )
    second = _state(previous=first.state, findings=[changed], head="head-2")
    record = second.state["findings"][0]
    assert record["severity"] == "S1"
    assert second.severity_conflict_ids == (record["finding_id"],)
    assert second.incomplete is True
    assert record["severity_observations"][-1]["disposition"] == "conflict"


def test_invalid_claim_on_matched_finding_keeps_accepted_severity_and_holds():
    first = _state(findings=[_valid()], head="head-1")
    invalid = _valid(severity="S1", impact_class="outage", impact_check="")
    second = _state(previous=first.state, findings=[invalid], head="head-2")
    record = second.state["findings"][0]
    assert record["severity"] == "S2"
    assert second.severity_invalid_ids == (record["finding_id"],)
    assert second.incomplete is True
    assert record["severity_observations"][-1]["disposition"] == "conflict"


def test_missing_claim_keeps_accepted_severity():
    first = _state(findings=[_valid()], head="head-1")
    second = _state(previous=first.state, findings=[_legacy()], head="head-2")
    record = second.state["findings"][0]
    assert record["severity"] == "S2"
    assert second.severity_conflict_ids == ()
    assert second.incomplete is False
    gate = evaluate_finding_gate(second.state, incomplete=second.incomplete)
    assert gate.decision == "changes_required"
    assert gate.allowed is False


def test_observations_are_capped_for_adjudication():
    state = _state(findings=[_valid()], head="head-1").state
    downgrade = _valid(severity="S3", impact_class="limitation-workaround")
    for index in range(12):
        result = _state(previous=state, findings=[downgrade], head=f"head-{index + 2}")
        assert result.severity_conflict_ids
        state = result.state
    record = state["findings"][0]
    assert len(record["severity_observations"]) == 10
    assert record["severity"] == "S2"
    assert parse_review_state(serialize_review_state(state)).valid is True


def test_resolved_finding_keeps_severity_history_and_reopens_on_new_head():
    first = _state(findings=[_valid()], head="head-1")
    fixed = _state(previous=first.state, findings=[], head="head-2")
    record = fixed.state["findings"][0]
    assert record["state"] == "RESOLVED"
    assert record["severity"] == "S2"
    assert evaluate_finding_gate(fixed.state, incomplete=fixed.incomplete).allowed is True

    # Re-reported on a new head with a downgrade claim and unchanged source facts: reopened,
    # accepted severity kept, conflict recorded, held.
    reopened = _state(
        previous=fixed.state,
        findings=[_valid(severity="S3", impact_class="limitation-workaround")],
        head="head-3",
    )
    record = reopened.state["findings"][0]
    assert record["state"] == "ACTIVE"
    assert record["severity"] == "S2"
    assert reopened.severity_conflict_ids == (record["finding_id"],)
    assert reopened.incomplete is True


def test_deleted_file_resolution_cross_file_behaviour():
    previous = _state(
        findings=[_claim("S1", impact_class="security", path="deleted.py"),
                  _claim("S3", impact_class="limitation-workaround", path="keep.py",
                         anchor_symbol="keep_fn", anchor_cause="keeps a limitation")],
        head="head-1",
    ).state
    keep_finding = _claim("S3", impact_class="limitation-workaround", path="keep.py",
                          anchor_symbol="keep_fn", anchor_cause="keeps a limitation")
    partial = _state(
        previous=previous,
        findings=[keep_finding],
        head="head-2",
        allow_resolution=True,
    )
    # The deleted file is recorded as metadata; the cross-file finding still blocks approval.
    deleted_id = next(item["finding_id"] for item in partial.state["findings"] if item["path"] == "deleted.py")
    assert deleted_id in partial.resolved_ids
    gate = evaluate_finding_gate(partial.state, incomplete=partial.incomplete)
    assert gate.decision == "changes_required"
    assert gate.allowed is False

    # Without deletion evidence and with resolution not allowed, the deleted-file finding stays active.
    no_evidence = _state(previous=previous, findings=[keep_finding], head="head-2", allow_resolution=False)
    assert deleted_id not in no_evidence.resolved_ids
    assert evaluate_finding_gate(no_evidence.state, incomplete=no_evidence.incomplete).allowed is False

    # Both fixed on a later head: the deleted-file finding resolves through its recorded metadata
    # and the cross-file finding through the complete review.
    both_fixed = reconcile_review_findings(
        previous, [], allow_resolution=True, deleted_files=["deleted.py"],
        head_sha="head-2", timestamp="2026-01-01T00:02:00Z",
    )
    assert both_fixed.incomplete is False
    assert {item["state"] for item in both_fixed.state["findings"]} == {"RESOLVED"}
    assert evaluate_finding_gate(both_fixed.state, incomplete=both_fixed.incomplete).allowed is True


def test_gate_escalates_the_verdict_and_adds_a_check_row():
    clear = {"recommendation": "no_concerns_found", "checks": [], "decided_by": []}
    clear_verdict = apply_finding_gate(
        clear, evaluate_finding_gate({"findings": []})
    )
    assert clear_verdict["recommendation"] == "no_concerns_found"
    assert clear_verdict["checks"][-1]["name"] == "Finding severity"
    assert clear_verdict["checks"][-1]["passed"] is True

    blocked_state = _state(findings=[_claim("S1", impact_class="security")]).state
    blocked = apply_finding_gate(
        clear, evaluate_finding_gate(blocked_state)
    )
    assert blocked["recommendation"] == "changes_required"
    assert blocked["checks"][-1]["passed"] is False
    assert any("finding gate" in item for item in blocked["decided_by"])

    question_state = _state(findings=[_claim("S5")]).state
    held = apply_finding_gate(clear, evaluate_finding_gate(question_state))
    assert held["recommendation"] == "needs_review"
    assert held["checks"][-1]["passed"] is False

    incomplete = apply_finding_gate(clear, evaluate_finding_gate({"findings": []}, incomplete=True))
    assert incomplete["recommendation"] == "needs_review"

    # The model's own veto is never lowered by the finding gate.
    vetoed = apply_finding_gate(
        {"recommendation": "changes_required", "checks": [], "decided_by": ["model risk level: high"]},
        evaluate_finding_gate({"findings": []}),
    )
    assert vetoed["recommendation"] == "changes_required"


def _reviewer(provider):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = provider
    reviewer.pr_url = "https://example.test/pull/1"
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.remaining_files_list = []
    reviewer.partial_files_list = []
    reviewer.prediction = "review: {}"
    reviewer.review_chunk_count = 1
    reviewer.review_failed_chunk_count = 0
    reviewer.low_confidence_filtered_count = 0
    reviewer.verified_same_head = False
    reviewer._approval_unread_file_count = 0
    reviewer.vars = {"require_merge_recommendation": True, "require_risk_assessment": True}
    provider.supports_review_finding_state.return_value = True
    provider.is_comment_authored_by_pr_agent.return_value = True
    provider.get_issue_comments.return_value = []
    return reviewer


def _settings(monkeypatch):
    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", False)
    monkeypatch.setitem(settings.config, "enable_auto_approval", True)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_comment", True)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_finding_state", True)
    monkeypatch.setitem(settings.pr_reviewer, "require_merge_recommendation", True)
    monkeypatch.setitem(settings.pr_reviewer, "require_risk_assessment", True)
    monkeypatch.setitem(settings.pr_reviewer, "inline_key_issues", False)
    monkeypatch.setitem(settings.pr_reviewer, "publish_output_no_suggestions", False)
    return settings


def _prepare_flow(monkeypatch, review_payload, head="head-1"):
    _settings(monkeypatch)
    provider = MagicMock()
    provider.last_commit_id = head
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    diff_file = FilePatchInfo(
        base_file="", head_file="", patch="@@ -0,0 +1 @@\n+value = 1",
        filename="app.py", edit_type=EDIT_TYPE.MODIFIED, num_plus_lines=1, num_minus_lines=0,
    )
    provider.get_diff_files.return_value = [diff_file]
    provider.get_verdict_diff_files.return_value = [diff_file]
    provider.get_head_ci_status.return_value = "passed"
    provider.is_head_stale_against_base.return_value = False
    provider.are_all_authors_human.return_value = True
    provider.get_pr_file_paths.return_value = ["app.py"]
    provider.get_filtered_diff_file_names.return_value = []
    provider.auto_approve.return_value = True
    reviewer = _reviewer(provider)
    with (
        patch("pr_agent.commands.pr_reviewer.load_yaml", return_value={"review": review_payload}),
        patch("pr_agent.commands.pr_reviewer.github_action_output"),
        patch("pr_agent.commands.pr_reviewer.convert_to_markdown_v2", return_value="No major issues detected"),
    ):
        reviewer._prepare_pr_review()
    return reviewer, provider


def test_reconciled_verdict_blocks_approval_for_an_active_s2_finding(monkeypatch):
    issue = {
        "relevant_file": "app.py",
        "issue_header": "Possible Bug",
        "issue_content": "A cache miss returns None to the caller.",
        "start_line": 12,
        "end_line": 14,
        "existing_code": "return cache.get(key)",
        **_claim("S2"),
    }
    issue.pop("path", None)
    issue.pop("line_start", None)
    issue.pop("line_end", None)
    issue.pop("anchor_symbol", None)
    issue.pop("anchor_rule", None)
    issue.pop("anchor_cause", None)
    issue["anchor_symbol"] = "read_cache"
    issue["anchor_rule"] = "missing-default"
    issue["anchor_cause"] = "cache miss returns None"
    payload = {
        "key_issues_to_review": [issue],
        "merge_recommendation": "no_concerns_found",
        "risk_level": "low",
    }
    reviewer, provider = _prepare_flow(monkeypatch, payload)
    assert reviewer._merge_recommendation_status == "changes_required"
    assert reviewer._review_state_result.state["findings"][0]["severity"] == "S2"
    reviewer._approval_model_fields = ("no_concerns_found", "low")
    reviewer.auto_approve_logic(review_completed=True)
    provider.auto_approve.assert_not_called()
    provider.revoke_auto_approval.assert_called_once()


def test_reconciled_verdict_approves_clean_review_with_no_findings(monkeypatch):
    payload = {
        "key_issues_to_review": [],
        "merge_recommendation": "no_concerns_found",
        "risk_level": "low",
    }
    reviewer, provider = _prepare_flow(monkeypatch, payload)
    assert reviewer._merge_recommendation_status == "no_concerns_found"
    reviewer._approval_model_fields = ("no_concerns_found", "low")
    reviewer.auto_approve_logic(review_completed=True)
    provider.auto_approve.assert_called_once()


def test_reconciled_verdict_holds_an_s5_question(monkeypatch):
    issue = {
        "relevant_file": "app.py",
        "issue_header": "Possible Issue",
        "issue_content": "The fallback for a missing key is unclear.",
        "start_line": 12,
        "end_line": 14,
        "severity": "S5",
        "impact_class": "scope-question",
        "question": "Should a missing key return the caller default?",
        "impact_observed": "No documentation covers the missing-key path.",
        "anchor_symbol": "read_cache",
        "anchor_rule": "missing-default",
        "anchor_cause": "cache miss returns None",
    }
    payload = {
        "key_issues_to_review": [issue],
        "merge_recommendation": "no_concerns_found",
        "risk_level": "low",
    }
    reviewer, provider = _prepare_flow(monkeypatch, payload, head="head-1")
    assert reviewer._merge_recommendation_status == "needs_review"
    reviewer._approval_model_fields = ("no_concerns_found", "low")
    reviewer.auto_approve_logic(review_completed=True)
    provider.auto_approve.assert_not_called()
    provider.revoke_auto_approval.assert_called_once()


def test_reviewer_publishes_severity_badge_and_impact_evidence(monkeypatch):
    from pr_agent.algo.utils import convert_to_markdown_v2

    issue = {
        "relevant_file": "app.py",
        "issue_header": "Possible Bug",
        "issue_content": "A cache miss returns None to the caller.",
        "start_line": 12,
        "end_line": 14,
        "severity": "S2",
        "impact_class": "customer-impact",
        "impact_expected": "A missing key returns the caller's default.",
        "impact_trigger": "A missing key reaches read_cache.",
        "impact_observed": "The caller formats None and fails.",
        "impact_check": "Call read_cache with a missing key and format the result.",
    }
    markdown = convert_to_markdown_v2(
        {"review": {"key_issues_to_review": [issue]}},
        gfm_supported=False,
        git_provider=None,
    )
    assert "Possible Issue" in markdown
    assert "[S2 High]" in markdown
    assert "**Expected:** A missing key returns the caller's default." in markdown
    assert "**Check:** Call read_cache with a missing key and format the result." in markdown

    unverified = {**issue, "impact_check": ""}
    markdown = convert_to_markdown_v2(
        {"review": {"key_issues_to_review": [unverified]}},
        gfm_supported=False,
        git_provider=None,
    )
    assert "[severity unverified]" in markdown
