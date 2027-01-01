"""Regression cases required for the reviewer finding-loop fix (CX-35 A1-A5).

Each test is offline and deterministic: reconciliation is pure state logic, and
the reviewer-level cases drive PRReviewer._prepare_review_finding_state with a
stubbed provider. No model or network call is made.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from pr_agent.algo.comment_identity import PRReviewHeader
from pr_agent.algo.review_finding_state import (
    normalize_finding,
    parse_review_state,
    reconcile_review_findings,
    serialize_review_state,
)
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings


def _finding(body="The lock is never released.", path="app.py", start=10, end=10, **extra):
    return {"body": body, "path": path, "line_start": start, "line_end": end, **extra}


def _anchored(body="The lock is never released.", path="app.py", start=10, end=10,
              symbol="_save", rule="unreleased-lock", cause="lock acquired without release"):
    return _finding(body, path, start, end, anchor_symbol=symbol, anchor_rule=rule, anchor_cause=cause)


def _ids(state):
    return {item["path"]: item["finding_id"] for item in state["findings"]}


def _active_state(head_sha="head-1", findings=None):
    return reconcile_review_findings(
        None, findings if findings is not None else [_anchored()],
        allow_resolution=False, head_sha=head_sha,
    ).state


# 1. same-head resolution with positive per-finding evidence
def test_same_head_resolution_with_evidence():
    previous = _active_state("head-1")
    finding_id = previous["findings"][0]["finding_id"]

    result = reconcile_review_findings(
        previous, [], allow_resolution=True, head_sha="head-1",
        verified_same_head=True, same_head_evidence={finding_id: "quoted-code-absent"},
    )

    record = result.state["findings"][0]
    assert record["state"] == "RESOLVED"
    assert record["resolution_evidence"] == "quoted-code-absent"
    assert record["resolved_head_sha"] == "head-1"
    assert result.resolved_ids == (finding_id,)
    assert result.incomplete is False
    assert result.state["last_run"]["complete"] is True


# 2. same-head omission without evidence stays active and marks incomplete
def test_same_head_omission_stays_active_and_incomplete():
    previous = _active_state("head-1")
    finding_id = previous["findings"][0]["finding_id"]

    result = reconcile_review_findings(
        previous, [], allow_resolution=True, head_sha="head-1", verified_same_head=True,
    )

    record = result.state["findings"][0]
    assert record["state"] == "ACTIVE"
    assert "resolved_at" not in record
    assert result.resolved_ids == ()
    assert result.unverified_ids == (finding_id,)
    assert result.incomplete is True
    assert result.state["last_run"]["complete"] is False
    assert result.state["last_run"]["kind"] == "partial"
    assert result.state["last_run"]["same_head_unverified"] == [finding_id]


# 3. repeated same-head run is idempotent
def test_repeated_same_head_run_is_idempotent():
    previous = _active_state("head-1")
    finding_id = previous["findings"][0]["finding_id"]
    evidence = {finding_id: "quoted-code-absent"}

    first = reconcile_review_findings(
        previous, [], allow_resolution=True, head_sha="head-1",
        verified_same_head=True, same_head_evidence=evidence, run_id="run-1",
    )
    second = reconcile_review_findings(
        first.state, [], allow_resolution=True, head_sha="head-1",
        verified_same_head=True, same_head_evidence=evidence, run_id="run-1",
    )

    assert first.resolved_ids == (finding_id,)
    assert second.resolved_ids == ()
    assert second.changed is False
    assert second.state == first.state
    assert second.state["findings"][0]["resolution_evidence"] == "quoted-code-absent"


# 4. new-head regression reopens, then a later complete review resolves it
def test_new_head_regression_reopens_and_later_resolves():
    active = _active_state("head-1")
    finding_id = active["findings"][0]["finding_id"]
    resolved = reconcile_review_findings(
        active, [], allow_resolution=True, head_sha="head-2",
    ).state
    assert resolved["findings"][0]["state"] == "RESOLVED"

    regressed = reconcile_review_findings(
        resolved, [_anchored()], allow_resolution=True, head_sha="head-3",
    )
    record = regressed.state["findings"][0]
    assert record["finding_id"] == finding_id
    assert record["state"] == "ACTIVE"
    assert record["reopened_count"] == 1
    assert regressed.reopened_ids == (finding_id,)
    assert regressed.incomplete is False

    fixed = reconcile_review_findings(
        regressed.state, [], allow_resolution=True, head_sha="head-4",
    )
    assert fixed.state["findings"][0]["state"] == "RESOLVED"
    assert fixed.resolved_ids == (finding_id,)


# 5. deletion plus source: deletion is metadata, not omitted source
def test_deletion_plus_source_resolves_deleted_finding_and_keeps_coverage_accurate():
    previous = reconcile_review_findings(
        None,
        [_finding("Deleted file defect.", "old.py", 3, 3),
         _finding("Fixed defect.", "kept.py", 4, 4)],
        allow_resolution=False, head_sha="head-1",
    ).state
    ids = _ids(previous)

    result = reconcile_review_findings(
        previous, [], allow_resolution=True, deleted_files=["old.py"],
        excluded_files=[], head_sha="head-2",
    )

    records = {item["finding_id"]: item for item in result.state["findings"]}
    assert records[ids["old.py"]]["state"] == "RESOLVED"
    assert records[ids["old.py"]]["resolution_evidence"] == "file-deleted"
    assert records[ids["kept.py"]]["state"] == "RESOLVED"
    assert "resolution_evidence" not in records[ids["kept.py"]]
    assert result.incomplete is False
    assert result.state["last_run"]["complete"] is True
    assert result.state["last_run"]["deleted_files"] == ["old.py"]
    assert result.state["last_run"]["excluded_files"] == []


# 6. deletion only: resolves on recorded deletion evidence and never approves
def test_deletion_only_resolves_deleted_findings_without_a_model_verdict():
    previous = reconcile_review_findings(
        None, [_finding("Deleted file defect.", "old.py", 3, 3), _finding("Other file.", "kept.py", 4, 4)],
        allow_resolution=False, head_sha="head-1",
    ).state
    ids = _ids(previous)

    result = reconcile_review_findings(
        previous, [], allow_resolution=False, deleted_files=["old.py"], head_sha="head-2",
    )

    records = {item["finding_id"]: item for item in result.state["findings"]}
    assert records[ids["old.py"]]["state"] == "RESOLVED"
    assert records[ids["old.py"]]["resolution_evidence"] == "file-deleted"
    assert records[ids["kept.py"]]["state"] == "ACTIVE"
    assert result.state["last_run"]["complete"] is False
    assert result.state["last_run"]["kind"] == "partial"
    assert result.state["last_run"]["deleted_files"] == ["old.py"]


# 7. legacy migration: pre-anchor state stays readable, upgrades on an exact prose match,
#    and a nearby reworded match is migrated but reported incomplete.
def test_legacy_state_migration_and_ambiguous_reworded_match():
    legacy = _finding("The lock is never released.")
    legacy_state = reconcile_review_findings(
        None, [legacy], allow_resolution=False, head_sha="head-1",
    ).state
    old_record = dict(legacy_state["findings"][0])
    old_record.pop("legacy_finding_id")  # as written before anchors existed
    legacy_state = {**legacy_state, "findings": [old_record]}
    old_id = old_record["finding_id"]
    marker = serialize_review_state(legacy_state)
    assert parse_review_state(f"review\n{marker}").valid is True

    # Exact prose match keeps the legacy identity and upgrades the schema in place.
    exact = reconcile_review_findings(
        legacy_state, [legacy], allow_resolution=False, head_sha="head-1",
    )
    assert exact.state["findings"][0]["finding_id"] == old_id
    assert exact.state["findings"][0]["legacy_finding_id"] == old_id
    assert exact.incomplete is False

    # A reworded anchored finding nearby is migrated, reported and marks the run incomplete.
    reworded = _anchored(body="The lock stays held after an error.")
    migrated = reconcile_review_findings(
        legacy_state, [reworded], allow_resolution=True, head_sha="head-2",
    )
    new_id = normalize_finding(reworded)["finding_id"]
    assert migrated.state["findings"][0]["finding_id"] == new_id
    assert migrated.state["findings"][0]["migrated_from"] == old_id
    assert migrated.migrated_ids == (new_id,)
    assert migrated.ambiguous_ids == (new_id,)
    assert migrated.incomplete is True
    assert migrated.state["last_run"]["complete"] is False


# 8. ambiguous / reworded identities are reported, never silently merged or dropped
def test_ambiguous_match_keeps_both_records_and_marks_incomplete():
    legacy_state = reconcile_review_findings(
        None, [_finding("The lock is never released.")], allow_resolution=True, head_sha="head-1",
    ).state
    legacy_state["findings"][0].pop("legacy_finding_id")
    legacy_id = legacy_state["findings"][0]["finding_id"]
    anchor = _anchored()
    anchor_id = normalize_finding(anchor)["finding_id"]
    previous = {
        "schema_version": 1,
        "findings": [
            legacy_state["findings"][0],
            {**normalize_finding(anchor), "first_seen": "2026-01-01T00:00:00Z",
             "last_seen": "2026-01-01T00:00:00Z"},
        ],
        "last_run": legacy_state["last_run"],
    }

    result = reconcile_review_findings(previous, [anchor], allow_resolution=True, head_sha="head-2")

    assert result.ambiguous_ids == (anchor_id,)
    assert result.incomplete is True
    assert result.resolved_ids == ()
    ids = {item["finding_id"] for item in result.state["findings"]}
    assert ids == {legacy_id, anchor_id}
    assert result.state["last_run"]["complete"] is False
    assert result.state["last_run"]["ambiguous_matches"] == [anchor_id]


# 9. reviewer-level: dropped finding and finding-budget exhaustion still block resolution
def _reviewer_with_previous(monkeypatch, previous, *, last_commit_id="head-2"):
    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", False)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_comment", True)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_finding_state", True)
    header = f"{PRReviewHeader.REGULAR.value} 🔍"
    provider = MagicMock()
    provider.last_commit_id = last_commit_id
    comments = [SimpleNamespace(body=f"{header}\n\nold review\n\n{serialize_review_state(previous)}")]
    provider.get_issue_comments.return_value = comments
    provider.get_issue_comments_newest_first.return_value = comments
    provider.is_supported.side_effect = lambda capability: capability == "get_issue_comments"
    provider.supports_review_finding_state.return_value = True
    provider.is_comment_authored_by_pr_agent.return_value = True
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = provider
    reviewer.pr_url = "https://example.test/pull/1"
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.remaining_files_list = []
    reviewer.partial_files_list = []
    reviewer.prediction = "review: {}"
    reviewer._review_state_block_reason = None
    return reviewer, settings


def test_dropped_finding_still_blocks_resolution_and_marks_incomplete(monkeypatch):
    previous = _active_state("head-1")
    finding_id = previous["findings"][0]["finding_id"]
    reviewer, _settings = _reviewer_with_previous(monkeypatch, previous)

    # One reported issue has no file, so it cannot be tracked and is dropped from state.
    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": [
        {"issue_header": "Possible Issue", "issue_content": "No location.", "start_line": 1, "end_line": 1},
    ]}})

    result = reviewer._review_state_result
    assert result.state["findings"][0]["finding_id"] == finding_id
    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.resolved_ids == ()
    assert result.state["last_run"]["complete"] is False
    assert result.state["last_run"]["kind"] == "partial"


def test_finding_budget_exhaustion_still_blocks_resolution_and_marks_incomplete(monkeypatch):
    previous = _active_state("head-1")
    finding_id = previous["findings"][0]["finding_id"]
    reviewer, settings = _reviewer_with_previous(monkeypatch, previous)
    monkeypatch.setitem(settings.pr_reviewer, "num_max_findings", 1)

    reviewer._prepare_review_finding_state({"review": {"key_issues_to_review": [
        {"relevant_file": "other.py", "issue_header": "Possible Issue",
         "issue_content": "A different finding fills the budget.", "start_line": 2, "end_line": 2},
    ]}})

    result = reviewer._review_state_result
    records = {item["finding_id"]: item for item in result.state["findings"]}
    assert records[finding_id]["state"] == "ACTIVE"
    assert finding_id not in result.resolved_ids
    assert result.state["last_run"]["complete"] is False
    assert result.state["last_run"]["kind"] == "partial"
