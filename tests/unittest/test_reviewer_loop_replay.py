"""Offline replay of the recorded finding state of PRs #6, #9 and #34.

The fixtures are the exact review-state markers read from the three stuck pull
requests on 2027-01-01 (legacy prose state, before anchors existed):

- bot-dashboard #6 at 73425a728dd62285f3b6a246c1d5db1f55fda8fe (16 findings)
- pr-agent-deploy #9 at 4940f752ae3bc6717fc8ff4f4dc94868a42755b2 (1 finding)
- ruskdesk #34 at e80fe285ddc065151b4bdc09a9a61d55c01443d0 (7 findings, partial
  because .github/workflows/production.yml was counted as excluded)

No model or network call is made: a recorded fresh review is replayed as an
empty current finding list, which is the state a fresh independent review
leaves when it does not report the old findings. This checks parsing, identity
matching, new-head resolution, same-head behaviour and legacy migration only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from pr_agent.algo.review_finding_state import (
    normalize_finding,
    parse_review_state,
    reconcile_review_findings,
    render_previous_findings,
    serialize_review_state,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cx35_replay"

CASES = {
    "6": {"repo": "bot-dashboard", "head": "73425a728dd62285f3b6a246c1d5db1f55fda8fe", "findings": 16},
    "9": {"repo": "pr-agent-deploy", "head": "4940f752ae3bc6717fc8ff4f4dc94868a42755b2", "findings": 1},
    "34": {"repo": "ruskdesk", "head": "e80fe285ddc065151b4bdc09a9a61d55c01443d0", "findings": 7},
}


def _load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def _by_state(state, value):
    return [item for item in state["findings"] if item["state"] == value]


@pytest.mark.parametrize("name", sorted(CASES))
def test_recorded_state_parses_as_legacy_state_and_round_trips(name):
    state = _load(name)
    case = CASES[name]

    assert state["schema_version"] == 1
    assert len(state["findings"]) == case["findings"]
    assert state["last_run"]["head_sha"] == case["head"]
    assert all("anchor_symbol" not in item and "legacy_finding_id" not in item for item in state["findings"])
    marker = serialize_review_state(state)
    parsed = parse_review_state(f"review\n{marker}")
    assert parsed.present and parsed.valid and parsed.state == state
    # Only ACTIVE findings would ever be rendered for an auxiliary view; resolved text never is.
    rendered = render_previous_findings(parsed.state, 8000)
    entries = json.loads(rendered) if rendered else []
    active = _by_state(state, "ACTIVE")
    for entry in entries:
        assert any(
            item["path"] == entry["relevant_file"] and item["body"].endswith(entry["issue_content"])
            for item in active
        )
    for item in _by_state(state, "RESOLVED"):
        content = item["body"].split("\n\n", 1)[-1]
        assert content not in rendered


@pytest.mark.parametrize("name", sorted(CASES))
def test_fresh_complete_review_on_a_new_head_resolves_the_recorded_active_findings(name):
    state = _load(name)
    previous_active = _by_state(state, "ACTIVE")
    previous_resolved = _by_state(state, "RESOLVED")

    result = reconcile_review_findings(
        state, [], allow_resolution=True, excluded_files=[], deleted_files=[],
        head_sha="f" * 40, run_id="replay-new-head",
    )

    records = {item["finding_id"]: item for item in result.state["findings"]}
    for item in previous_active:
        assert records[item["finding_id"]]["state"] == "RESOLVED"
        assert records[item["finding_id"]]["resolved_head_sha"] == "f" * 40
    for item in previous_resolved:
        assert records[item["finding_id"]]["state"] == "RESOLVED"
    assert result.reopened_ids == ()
    assert result.incomplete is False
    assert result.state["last_run"]["complete"] is True
    assert result.state["last_run"]["kind"] == "full"
    assert result.state["last_run"]["excluded_files"] == []
    assert result.state["last_run"]["deleted_files"] == []


@pytest.mark.parametrize("name", sorted(CASES))
def test_normal_same_head_review_keeps_the_recorded_active_findings_active(name):
    state = _load(name)
    head = state["last_run"]["head_sha"]
    previous_active = _by_state(state, "ACTIVE")

    result = reconcile_review_findings(
        state, [], allow_resolution=True, head_sha=head,
    )

    records = {item["finding_id"]: item for item in result.state["findings"]}
    for item in previous_active:
        assert records[item["finding_id"]]["state"] == "ACTIVE"
    assert result.resolved_ids == ()
    assert result.unverified_ids == ()


@pytest.mark.parametrize("name", sorted(CASES))
def test_verified_same_head_without_evidence_keeps_legacy_findings_active_and_incomplete(name):
    state = _load(name)
    head = state["last_run"]["head_sha"]
    previous_active = _by_state(state, "ACTIVE")
    ids = tuple(sorted(item["finding_id"] for item in previous_active))

    result = reconcile_review_findings(
        state, [], allow_resolution=True, head_sha=head,
        verified_same_head=True, same_head_evidence={},
    )

    records = {item["finding_id"]: item for item in result.state["findings"]}
    for finding_id in ids:
        assert records[finding_id]["state"] == "ACTIVE"
        assert "resolution_evidence" not in records[finding_id]
    assert result.resolved_ids == ()
    assert result.unverified_ids == ids
    assert result.incomplete is True
    assert result.state["last_run"]["complete"] is False
    assert result.state["last_run"]["kind"] == "partial"
    assert result.state["last_run"]["same_head_unverified"] == list(ids)


def test_ruskdesk_34_partial_exclusion_clears_when_deletion_is_metadata_only():
    state = _load("34")
    assert state["last_run"]["excluded_files"] == [".github/workflows/production.yml"]
    assert state["last_run"]["complete"] is False

    result = reconcile_review_findings(
        state, [], allow_resolution=True, excluded_files=[],
        deleted_files=[".github/workflows/production.yml"], head_sha="f" * 40,
    )

    records = {item["finding_id"]: item for item in result.state["findings"]}
    for item in _by_state(state, "ACTIVE"):
        assert records[item["finding_id"]]["state"] == "RESOLVED"
        if item["path"] == ".github/workflows/production.yml":
            assert records[item["finding_id"]]["resolution_evidence"] == "file-deleted"
    assert result.incomplete is False
    assert result.state["last_run"]["complete"] is True
    assert result.state["last_run"]["kind"] == "full"
    assert result.state["last_run"]["excluded_files"] == []
    assert result.state["last_run"]["deleted_files"] == [".github/workflows/production.yml"]


def test_pr_agent_deploy_9_legacy_record_migrates_on_a_reworded_anchor_match():
    state = _load("9")
    old = state["findings"][0]
    head = state["last_run"]["head_sha"]
    reworded = {
        "path": old["path"],
        "body": "Reworded description of the unresolved-login bypass.",
        "line_start": old["line_start"],
        "line_end": old["line_end"],
        "anchor_symbol": "is_trusted_push_bot",
        "anchor_rule": "unresolved-own-login-bypass",
        "anchor_cause": "unresolved reviewer login lets its own push through",
    }
    new_id = normalize_finding(reworded)["finding_id"]

    result = reconcile_review_findings(
        state, [reworded], allow_resolution=True, head_sha=head,
    )

    records = {item["finding_id"]: item for item in result.state["findings"]}
    assert new_id in records
    assert records[new_id]["state"] == "ACTIVE"
    assert records[new_id]["migrated_from"] == old["finding_id"]
    assert records[new_id]["first_seen"] == old["first_seen"]
    assert result.migrated_ids == (new_id,)
    assert result.ambiguous_ids == (new_id,)
    assert result.incomplete is True
    assert result.state["last_run"]["complete"] is False
