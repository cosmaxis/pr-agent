import json
from itertools import permutations

import pytest

from pr_agent.algo import review_finding_state as state_module
from pr_agent.algo.findings import Finding
from pr_agent.algo.review_finding_state import (
    append_review_state,
    normalize_finding,
    normalize_findings,
    parse_review_state,
    reconcile_review_findings,
    same_head_absence_evidence,
    serialize_review_state,
)


def _finding(body="The lock is never released.", path="app.py", start=10, end=10):
    return {
        "body": body,
        "path": path,
        "line_start": start,
        "line_end": end,
    }


def test_finding_identity_ignores_small_text_normalization_changes():
    first = reconcile_review_findings(
        None,
        [_finding("The   lock is never released.")],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    )
    second = reconcile_review_findings(
        first.state,
        [_finding("the lock is never released.")],
        allow_resolution=True,
        timestamp="2026-01-01T00:01:00Z",
    )

    assert second.state["findings"][0]["finding_id"] == first.state["findings"][0]["finding_id"]
    assert second.state["findings"][0]["state"] == "ACTIVE"


def test_first_run_marks_current_findings_active_without_resolving_anything():
    result = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    )

    assert result.changed is True
    assert result.resolved_ids == ()
    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.state["findings"][0]["first_seen"] == "2026-01-01T00:00:00Z"


def test_complete_full_review_marks_absent_active_finding_resolved():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="head-2",
        run_id="run-2",
        timestamp="2026-01-01T00:01:00Z",
    )

    finding = result.state["findings"][0]
    assert finding["state"] == "RESOLVED"
    assert finding["resolved_head_sha"] == "head-2"
    assert finding["resolution_run_id"] == "run-2"
    assert result.resolved_ids == (finding["finding_id"],)


def test_same_head_absence_does_not_resolve_active_finding():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:01:00Z",
    )

    finding = result.state["findings"][0]
    assert finding["state"] == "ACTIVE"
    assert result.resolved_ids == ()
    assert "resolved_at" not in finding
    assert "resolved_head_sha" not in finding
    assert result.state["last_run"] == {
        "complete": True,
        "deleted_files": [],
        "excluded_files": [],
        "head_sha": "head-1",
        "kind": "full",
        "run_id": "",
    }


def test_different_head_with_resolution_disabled_preserves_active_finding():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=False,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
    )

    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.resolved_ids == ()


def test_missing_previous_head_sha_preserves_active_finding():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
    )

    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.resolved_ids == ()


def test_missing_current_head_sha_preserves_active_finding():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="",
        timestamp="2026-01-01T00:01:00Z",
    )

    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.resolved_ids == ()


def test_same_head_then_changed_head_resolves_only_after_code_changes():
    first = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    )
    same_head = reconcile_review_findings(
        first.state,
        [],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:01:00Z",
    )
    changed_head = reconcile_review_findings(
        same_head.state,
        [],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:02:00Z",
    )

    assert first.state["findings"][0]["state"] == "ACTIVE"
    assert same_head.state["findings"][0]["state"] == "ACTIVE"
    assert same_head.resolved_ids == ()
    assert changed_head.state["findings"][0]["state"] == "RESOLVED"
    assert changed_head.resolved_ids == (
        changed_head.state["findings"][0]["finding_id"],
    )


def test_incremental_absence_is_not_negative_evidence():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=False,
        timestamp="2026-01-01T00:01:00Z",
    )

    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.resolved_ids == ()


def test_token_budget_exclusion_is_not_negative_evidence():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [],
        allow_resolution=False,
        excluded_files=["app.py"],
        timestamp="2026-01-01T00:01:00Z",
    )

    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert result.state["last_run"]["excluded_files"] == ["app.py"]


def test_resolved_finding_reappearing_becomes_active_with_reopen_metadata():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    previous = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [_finding()],
        allow_resolution=True,
        head_sha="head-3",
        timestamp="2026-01-01T00:02:00Z",
    )

    finding = result.state["findings"][0]
    assert finding["state"] == "ACTIVE"
    assert finding["reopened_count"] == 1
    assert "reopened_at" in finding
    assert result.reopened_ids == (finding["finding_id"],)


def test_multiple_findings_reconcile_independently():
    finding_a = _finding("A", "a.py")
    finding_b = _finding("B", "b.py")
    previous = reconcile_review_findings(
        None,
        [finding_a, finding_b],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state

    result = reconcile_review_findings(
        previous,
        [finding_a, _finding("C", "c.py")],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
    )
    states = {item["path"]: item["state"] for item in result.state["findings"]}

    assert states == {"a.py": "ACTIVE", "b.py": "RESOLVED", "c.py": "ACTIVE"}


def test_state_marker_round_trips_deterministically():
    state = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state

    body = serialize_review_state(state)
    parsed = parse_review_state(f"review\n{body}")

    assert parsed.present is True
    assert parsed.valid is True
    assert parsed.state == state
    assert serialize_review_state(parsed.state) == body


def test_missing_state_marker_is_a_valid_cold_start():
    parsed = parse_review_state("## PR Reviewer Guide\n\nCurrent review")

    assert parsed.present is False
    assert parsed.valid is True
    assert parsed.state is None


@pytest.mark.parametrize(
    "body",
    [
        "review\n<!-- pr-agent-review-state:v1\nnot-json\n-->",
        "review\n<!-- pr-agent-review-state:v1\n{\"schema_version\":1",
        "review\n<!-- pr-agent-review-state:v2\n{}\n-->",
        "review\n<!-- pr-agent-review-state:v1\n{}\n-->\n<!-- pr-agent-review-state:v1\n{}\n-->",
    ],
)
def test_invalid_state_marker_fails_closed(body):
    parsed = parse_review_state(body)

    assert parsed.present is True
    assert parsed.valid is False
    assert parsed.state is None


@pytest.mark.parametrize("field", ["path", "body"])
def test_non_string_finding_field_fails_closed(field):
    finding = {"finding_id": "abc", "state": "ACTIVE", "body": "body", "path": "app.py", field: ["not", "text"]}
    payload = {"schema_version": 1, "findings": [finding], "last_run": {}}

    parsed = parse_review_state(f"<!-- pr-agent-review-state:v1\n{json.dumps(payload)}\n-->")

    assert parsed.valid is False


def test_unknown_finding_state_fails_closed():
    payload = {
        "schema_version": 1,
        "findings": [{
            "finding_id": "abc",
            "state": "UNKNOWN",
            "body": "body",
            "path": "app.py",
        }],
        "last_run": {},
    }
    parsed = parse_review_state(
        f"<!-- pr-agent-review-state:v1\n{json.dumps(payload)}\n-->"
    )

    assert parsed.present is True
    assert parsed.valid is False
    assert parsed.state is None


def test_resolved_render_is_collapsed_and_state_marker_is_hidden():
    previous = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    resolved = reconcile_review_findings(
        previous,
        [],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
    ).state

    body = append_review_state("## PR Reviewer Guide\n\nCurrent review", resolved)

    assert "<details>" in body
    assert "Resolved findings" in body
    assert "The lock is never released." in body
    assert "<!-- pr-agent-review-state:v1" in body


def test_append_review_state_reserves_space_for_complete_marker():
    state = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state
    marker = serialize_review_state(state)

    body = append_review_state(
        "human-readable review " + "x" * 500,
        state,
        max_chars=len(marker) + 32,
    )

    parsed = parse_review_state(body)
    assert len(body) <= len(marker) + 32
    assert parsed.valid is True
    assert parsed.state == state


def test_resolved_retention_never_drops_active_findings():
    active = _finding("active", "active.py")
    old = [
        _finding(f"resolved-{index}", f"resolved-{index}.py")
        for index in range(25)
    ]
    previous = reconcile_review_findings(
        None,
        [active, *old],
        allow_resolution=True,
        head_sha="head-1",
        timestamp="2026-01-01T00:00:00Z",
    ).state
    previous = reconcile_review_findings(
        previous,
        [active],
        allow_resolution=True,
        head_sha="head-2",
        timestamp="2026-01-01T00:01:00Z",
        max_resolved_findings=20,
    ).state

    paths = {item["path"] for item in previous["findings"]}
    resolved = [item for item in previous["findings"] if item["state"] == "RESOLVED"]

    assert "active.py" in paths
    assert len(resolved) == 20


def test_invalid_reopen_metadata_fails_closed():
    payload = {
        "schema_version": 1,
        "findings": [{
            "finding_id": "abc",
            "state": "RESOLVED",
            "body": "body",
            "path": "app.py",
            "reopened_count": "not-an-int",
        }],
        "last_run": {},
    }
    parsed = parse_review_state(f"<!-- pr-agent-review-state:v1\n{json.dumps(payload)}\n-->")
    assert parsed.present is True
    assert parsed.valid is False
    assert parsed.state is None


def test_parse_duplicate_marker_uses_namespace_guard_before_regex(monkeypatch):
    class RejectingPattern:
        def finditer(self, *_args, **_kwargs):
            raise AssertionError("regex scan should not run for duplicate markers")

    monkeypatch.setattr(state_module, "_STATE_MARKER_RE", RejectingPattern())
    body = (
        f"{state_module._STATE_MARKER_NAMESPACE} first\n"
        f"{state_module._STATE_MARKER_NAMESPACE} second"
    )

    parsed = state_module.parse_review_state(body)

    assert parsed.present is True
    assert parsed.valid is False


def test_append_duplicate_marker_uses_namespace_guard_before_substitution(monkeypatch):
    state = reconcile_review_findings(
        None,
        [_finding()],
        allow_resolution=True,
        timestamp="2026-01-01T00:00:00Z",
    ).state

    class RejectingPattern:
        def sub(self, *_args, **_kwargs):
            raise AssertionError("regex substitution should not run for duplicate markers")

    monkeypatch.setattr(state_module, "_STATE_MARKER_RE", RejectingPattern())
    body = (
        f"human review\n{state_module._STATE_MARKER_NAMESPACE} first\n"
        f"{state_module._STATE_MARKER_NAMESPACE} second"
    )

    result = append_review_state(body, state)

    assert result.count(state_module._STATE_MARKER_NAMESPACE) == 1


def test_finding_id_unchanged_by_fix():
    issue = {
        "relevant_file": "app.py",
        "issue_header": "Possible Bug",
        "issue_content": "The lock is never released.",
        "start_line": 10,
        "end_line": 10,
    }
    plain = normalize_finding(Finding.from_review_issue(issue))
    with_fix = normalize_finding(
        Finding.from_review_issue({**issue, "existing_code": "lock.acquire()", "improved_code": "with lock: ..."})
    )

    assert with_fix["finding_id"] == plain["finding_id"]
    # The quoted defective code is kept as same-head verification evidence, not as identity.
    assert with_fix["existing_code"] == "lock.acquire()"
    assert "existing_code" not in plain


@pytest.mark.parametrize("field", ["body", "path", "excluded_files"])
def test_state_marker_round_trips_comment_delimiters(field):
    marker_text = "<!-- pr-agent-review-state --> --!>"
    finding = _finding()
    kwargs = {}
    if field == "excluded_files":
        kwargs["excluded_files"] = [f"src/{marker_text}.py"]
    else:
        finding[field] = marker_text
    state = reconcile_review_findings(None, [finding], allow_resolution=True, **kwargs).state

    marker = serialize_review_state(state)
    parsed = parse_review_state(marker)

    assert marker.count(state_module._STATE_MARKER_NAMESPACE) == 1
    assert parsed.present and parsed.valid
    assert parsed.state == state
    assert state_module.split_review_state_marker(f"review\n{marker}") == ("review", marker)
    assert not parse_review_state(f"{marker}\n{marker}").valid


@pytest.mark.parametrize(
    ("path", "heading"),
    [
        ("src/app.py", "### `src/app.py:10-12`"),
        ("src/[name]*.py", "### `src/[name]*.py:10-12`"),
        ("src/name\n### extra.py", "### `src/name\\n### extra.py:10-12`"),
        ("src/`name`.py", "### ``src/`name`.py:10-12``"),
        ("src/<!-- pr-agent-review-state.py", r"### `src/<\! pr-agent-review-state.py:10-12`"),
    ],
)
def test_resolved_finding_location_keeps_state_and_markdown_intact(path, heading):
    active = reconcile_review_findings(
        None, [_finding(path=path, start=10, end=12)], allow_resolution=True, head_sha="head-1",
    ).state
    resolved = reconcile_review_findings(active, [], allow_resolution=True, head_sha="head-2").state

    body = append_review_state("Current review", resolved)
    parsed = parse_review_state(body)

    assert heading in body.splitlines()
    assert body.count(state_module._STATE_MARKER_NAMESPACE) == 1
    assert parsed.valid and parsed.state == resolved
    assert parsed.state["findings"][0]["path"] == path


def test_resolved_finding_body_preserves_state_marker_integrity():
    prose = (
        "The parser mishandles this marker:\n"
        "```html\n<!-- pr-agent-review-state -->\n```\n"
        "Preserve this explanation."
    )
    active = reconcile_review_findings(
        None, [_finding(prose)], allow_resolution=True, head_sha="head-1",
    ).state
    loaded = parse_review_state(append_review_state("Current review", active))
    assert loaded.valid and loaded.state == active
    resolved = reconcile_review_findings(
        loaded.state, [], allow_resolution=True, head_sha="head-2",
    ).state

    comment = append_review_state("Current review", resolved)
    parsed = parse_review_state(comment)
    visible, marker = state_module.split_review_state_marker(comment)

    assert comment.count(state_module._STATE_MARKER_NAMESPACE) == 1
    assert parsed.valid and parsed.state == resolved
    assert marker
    assert r"<\!-- pr-agent-review-state -->" in visible
    assert "Preserve this explanation." in visible
    assert parsed.state["findings"][0]["body"] == prose
    assert parsed.state["findings"][0]["finding_id"] == active["findings"][0]["finding_id"]


def _anchored(body="The lock is never released.", path="app.py", start=10, end=10, **anchor):
    return {
        "body": body,
        "path": path,
        "line_start": start,
        "line_end": end,
        "anchor_symbol": anchor.get("symbol", "_save"),
        "anchor_rule": anchor.get("rule", "unreleased-lock"),
        "anchor_cause": anchor.get("cause", "lock acquired without release"),
    }


def test_anchor_identity_matches_a_reworded_finding():
    first = reconcile_review_findings(
        None, [_anchored()], allow_resolution=True, head_sha="head-1", timestamp="2026-01-01T00:00:00Z",
    )
    finding_id = first.state["findings"][0]["finding_id"]
    second = reconcile_review_findings(
        first.state,
        [_anchored(body="The error path leaves the lock held.", start=14, end=16)],
        allow_resolution=True, head_sha="head-2", timestamp="2026-01-01T00:01:00Z",
    )

    assert len(second.state["findings"]) == 1
    record = second.state["findings"][0]
    assert record["finding_id"] == finding_id
    assert record["state"] == "ACTIVE"
    assert record["first_seen"] == "2026-01-01T00:00:00Z"
    assert record["last_seen"] == "2026-01-01T00:01:00Z"
    assert record["body"] == "The error path leaves the lock held."
    assert second.reopened_ids == ()
    assert second.ambiguous_ids == ()
    assert second.incomplete is False


def test_anchor_identity_keeps_a_genuinely_new_defect_at_the_same_lines_separate():
    first = reconcile_review_findings(
        None, [_anchored()], allow_resolution=False, head_sha="head-1", timestamp="2026-01-01T00:00:00Z",
    )
    second = reconcile_review_findings(
        first.state,
        [_anchored(body="A different defect.", rule="wrong-order", cause="release before use")],
        allow_resolution=False, head_sha="head-1", timestamp="2026-01-01T00:01:00Z",
    )

    assert len(second.state["findings"]) == 2
    assert {record["state"] for record in second.state["findings"]} == {"ACTIVE"}


def test_anchor_identity_ignores_anchor_case_and_whitespace():
    first = reconcile_review_findings(
        None, [_anchored()], allow_resolution=False, head_sha="head-1",
    )
    second = reconcile_review_findings(
        first.state,
        [_anchored(symbol="  _SAVE ", rule="Unreleased-Lock", cause="lock acquired   without release")],
        allow_resolution=False, head_sha="head-1",
    )

    assert len(second.state["findings"]) == 1
    assert second.state["findings"][0]["finding_id"] == first.state["findings"][0]["finding_id"]


def test_anchor_state_round_trips_and_rejects_bad_anchor_types():
    state = reconcile_review_findings(
        None, [dict(_anchored(), existing_code="lock.acquire()\nreturn")],
        allow_resolution=True, head_sha="head-1",
    ).state

    marker = serialize_review_state(state)
    parsed = parse_review_state(f"review\n{marker}")

    assert parsed.valid and parsed.state == state
    record = parsed.state["findings"][0]
    assert record["anchor_symbol"] == "_save"
    assert record["anchor_rule"] == "unreleased-lock"
    assert record["anchor_cause"] == "lock acquired without release"
    assert record["existing_code"] == "lock.acquire()\nreturn"
    assert record["legacy_finding_id"]

    bad = json.loads(json.dumps(state))
    bad["findings"][0]["anchor_rule"] = 7
    parsed_bad = parse_review_state(
        f"<!-- pr-agent-review-state:v1\n{json.dumps(bad)}\n-->"
    )
    assert parsed_bad.present is True
    assert parsed_bad.valid is False


def test_legacy_record_migrates_to_anchor_identity_and_reports_it():
    legacy = _finding("The lock is never released.")
    legacy_state = reconcile_review_findings(
        None, [legacy], allow_resolution=True, head_sha="head-1", timestamp="2026-01-01T00:00:00Z",
    ).state
    # Emulate a state marker written before anchors existed: finding_id is the prose fingerprint
    # and neither anchor fields nor legacy_finding_id are stored.
    old_record = dict(legacy_state["findings"][0])
    old_record.pop("legacy_finding_id")
    legacy_state = {**legacy_state, "findings": [old_record]}
    assert "anchor_symbol" not in old_record
    assert "legacy_finding_id" not in old_record
    parsed_old = parse_review_state(f"review\n{serialize_review_state(legacy_state)}")
    assert parsed_old.valid is True

    reworded = _anchored(body="The lock stays held after an error.")
    migrated = reconcile_review_findings(
        legacy_state, [reworded], allow_resolution=True, head_sha="head-2", timestamp="2026-01-01T00:01:00Z",
    )

    assert migrated.incomplete is True
    assert migrated.ambiguous_ids == (migrated.state["findings"][0]["finding_id"],)
    assert migrated.migrated_ids == migrated.ambiguous_ids
    assert migrated.state["last_run"]["complete"] is False
    assert migrated.state["last_run"]["kind"] == "partial"
    assert migrated.state["last_run"]["ambiguous_matches"] == list(migrated.ambiguous_ids)
    assert len(migrated.state["findings"]) == 1
    record = migrated.state["findings"][0]
    assert record["finding_id"] != old_record["finding_id"]
    assert record["migrated_from"] == old_record["finding_id"]
    assert record["first_seen"] == "2026-01-01T00:00:00Z"
    assert record["anchor_symbol"] == "_save"


def test_unambiguous_legacy_prose_match_keeps_identity_and_upgrades_schema():
    legacy = _finding("The lock is never released.")
    legacy_state = reconcile_review_findings(
        None, [legacy], allow_resolution=True, head_sha="head-1",
    ).state
    old_id = legacy_state["findings"][0]["finding_id"]

    result = reconcile_review_findings(
        legacy_state, [_finding("the lock is never released.")], allow_resolution=True, head_sha="head-1",
    )

    assert len(result.state["findings"]) == 1
    assert result.state["findings"][0]["finding_id"] == old_id
    assert result.state["findings"][0]["legacy_finding_id"] == old_id
    assert result.incomplete is False
    assert result.migrated_ids == ()


def test_ambiguous_anchor_and_location_candidates_keep_history_and_mark_incomplete():
    legacy = _finding("The lock is never released.")  # app.py lines 10-10, no anchor
    legacy_state = reconcile_review_findings(
        None, [legacy], allow_resolution=True, head_sha="head-1",
    ).state
    legacy_state["findings"][0].pop("legacy_finding_id")
    legacy_id = legacy_state["findings"][0]["finding_id"]
    anchor_id = normalize_finding(_anchored())["finding_id"]
    # Two stored records plausibly denote the same defect: one legacy prose record and one
    # anchor record with the same body at the same place.
    previous = {
        "schema_version": 1,
        "findings": [
            {**legacy_state["findings"][0]},
            {**normalize_finding(_anchored()), "first_seen": "2026-01-01T00:00:00Z",
             "last_seen": "2026-01-01T00:00:00Z"},
        ],
        "last_run": {"complete": True, "excluded_files": [], "head_sha": "head-1", "kind": "full", "run_id": ""},
    }
    assert anchor_id != legacy_id

    result = reconcile_review_findings(
        previous, [_anchored()], allow_resolution=True, head_sha="head-2",
        timestamp="2026-01-01T00:02:00Z",
    )

    assert result.ambiguous_ids == (anchor_id,)
    assert result.incomplete is True
    assert result.resolved_ids == ()
    assert result.state["last_run"]["complete"] is False
    assert result.state["last_run"]["kind"] == "partial"
    assert result.state["last_run"]["ambiguous_matches"] == [anchor_id]
    # Neither record is silently merged or dropped.
    ids = {record["finding_id"] for record in result.state["findings"]}
    assert ids == {legacy_id, anchor_id}
    assert {record["state"] for record in result.state["findings"]} == {"ACTIVE"}


def test_two_current_findings_claiming_one_legacy_record_are_both_reported_ambiguous():
    legacy_state = reconcile_review_findings(
        None, [_finding("The lock is never released.")], allow_resolution=True, head_sha="head-1",
    ).state
    legacy_id = legacy_state["findings"][0]["finding_id"]
    first = _anchored(body="First defect wording.", rule="unreleased-lock", cause="lock never released")
    second = _anchored(body="Second defect wording.", rule="double-release", cause="lock released twice")
    first_id = normalize_finding(first)["finding_id"]
    second_id = normalize_finding(second)["finding_id"]

    result = reconcile_review_findings(
        legacy_state, [first, second], allow_resolution=True, head_sha="head-2",
        timestamp="2026-01-01T00:02:00Z",
    )

    assert result.ambiguous_ids == tuple(sorted((first_id, second_id)))
    assert result.incomplete is True
    assert result.resolved_ids == ()
    ids = {record["finding_id"] for record in result.state["findings"]}
    assert legacy_id in ids
    # The current findings are kept as new active records, not merged into the legacy one or dropped.
    assert {first_id, second_id} <= ids
    assert result.state["last_run"]["complete"] is False


def _resolved_state(head_sha="head-2"):
    first = reconcile_review_findings(
        None, [_finding()], allow_resolution=True, head_sha="head-1", timestamp="2026-01-01T00:00:00Z",
    ).state
    return reconcile_review_findings(
        first, [], allow_resolution=True, head_sha=head_sha, timestamp="2026-01-01T00:01:00Z",
    ).state


def test_resolved_finding_reported_again_on_the_same_head_keeps_history_and_marks_incomplete():
    resolved = _resolved_state("head-2")
    finding_id = resolved["findings"][0]["finding_id"]

    result = reconcile_review_findings(
        resolved, [_finding()], allow_resolution=True, head_sha="head-2", timestamp="2026-01-01T00:02:00Z",
    )

    record = result.state["findings"][0]
    assert record["state"] == "RESOLVED"
    assert record["resolved_head_sha"] == "head-2"
    assert "reopened_count" not in record
    assert result.reopened_ids == ()
    assert result.ambiguous_ids == (finding_id,)
    assert result.incomplete is True
    assert result.state["last_run"]["complete"] is False
    assert result.state["last_run"]["kind"] == "partial"
    assert result.state["last_run"]["ambiguous_matches"] == [finding_id]
    assert result.changed is True


def test_resolved_finding_without_any_resolution_head_does_not_reopen():
    resolved = _resolved_state("head-2")
    resolved["findings"][0].pop("resolved_head_sha", None)
    resolved["last_run"]["head_sha"] = ""
    finding_id = resolved["findings"][0]["finding_id"]

    result = reconcile_review_findings(
        resolved, [_finding()], allow_resolution=True, head_sha="head-3",
    )

    assert result.state["findings"][0]["state"] == "RESOLVED"
    assert result.reopened_ids == ()
    assert result.ambiguous_ids == (finding_id,)
    assert result.incomplete is True


def test_nearby_location_migration_never_reopens_a_resolved_record():
    legacy = _finding("The lock is never released.")
    legacy_state = reconcile_review_findings(
        None, [legacy], allow_resolution=True, head_sha="head-1", timestamp="2026-01-01T00:00:00Z",
    ).state
    legacy_state["findings"][0].pop("legacy_finding_id")
    resolved = reconcile_review_findings(
        legacy_state, [], allow_resolution=True, head_sha="head-2", timestamp="2026-01-01T00:01:00Z",
    ).state
    legacy_id = resolved["findings"][0]["finding_id"]
    assert resolved["findings"][0]["state"] == "RESOLVED"

    result = reconcile_review_findings(
        resolved, [_anchored(body="Reworded legacy finding.")], allow_resolution=True, head_sha="head-3",
        timestamp="2026-01-01T00:02:00Z",
    )

    record = next(item for item in result.state["findings"] if item["finding_id"] == legacy_id)
    assert record["state"] == "RESOLVED"
    # History is kept as stored: an unverified nearby-location match does not rewrite it.
    assert "anchor_symbol" not in record
    assert "migrated_from" not in record
    assert result.reopened_ids == ()
    assert legacy_id in result.ambiguous_ids
    assert result.incomplete is True


def test_resolved_finding_reopens_only_on_a_new_head():
    resolved = _resolved_state("head-2")
    finding_id = resolved["findings"][0]["finding_id"]

    result = reconcile_review_findings(
        resolved, [_finding()], allow_resolution=True, head_sha="head-3", timestamp="2026-01-01T00:02:00Z",
    )

    record = result.state["findings"][0]
    assert record["state"] == "ACTIVE"
    assert record["reopened_count"] == 1
    assert result.reopened_ids == (finding_id,)
    assert result.incomplete is False


def _same_head_state_with_two_active():
    findings = [
        {**_finding("The lock is never released.", "app.py"), "anchor_symbol": "_save",
         "anchor_rule": "unreleased-lock", "anchor_cause": "lock never released"},
        {**_finding("The token is logged.", "b.py"), "anchor_symbol": "_log",
         "anchor_rule": "logged-secret", "anchor_cause": "token written to log"},
    ]
    return reconcile_review_findings(None, findings, allow_resolution=False, head_sha="head-1").state


def _ids_by_path(state):
    return {item["path"]: item["finding_id"] for item in state["findings"]}


def _app_finding():
    return {**_finding("The lock is never released.", "app.py"), "anchor_symbol": "_save",
            "anchor_rule": "unreleased-lock", "anchor_cause": "lock never released"}


def test_same_head_resolution_requires_the_explicit_verified_parameter():
    previous = _same_head_state_with_two_active()
    ids = _ids_by_path(previous)

    result = reconcile_review_findings(
        previous, [], allow_resolution=True, head_sha="head-1",
        same_head_evidence={ids["app.py"]: "quoted-code-absent"},
    )

    states = {item["finding_id"]: item["state"] for item in result.state["findings"]}
    assert states == {ids["app.py"]: "ACTIVE", ids["b.py"]: "ACTIVE"}
    assert result.resolved_ids == ()
    assert result.unverified_ids == ()
    assert result.incomplete is False
    assert all("resolution_evidence" not in item for item in result.state["findings"])


def test_verified_same_head_resolves_only_findings_with_positive_evidence():
    previous = _same_head_state_with_two_active()
    ids = _ids_by_path(previous)

    result = reconcile_review_findings(
        previous, [], allow_resolution=True, head_sha="head-1",
        verified_same_head=True, same_head_evidence={ids["app.py"]: "quoted-code-absent"},
    )

    records = {item["finding_id"]: item for item in result.state["findings"]}
    assert records[ids["app.py"]]["state"] == "RESOLVED"
    assert records[ids["app.py"]]["resolution_evidence"] == "quoted-code-absent"
    assert records[ids["app.py"]]["resolved_head_sha"] == "head-1"
    assert records[ids["b.py"]]["state"] == "ACTIVE"
    assert "resolved_at" not in records[ids["b.py"]]
    assert result.resolved_ids == (ids["app.py"],)
    assert result.unverified_ids == (ids["b.py"],)
    assert result.incomplete is True
    assert result.state["last_run"]["complete"] is False
    assert result.state["last_run"]["kind"] == "partial"
    assert result.state["last_run"]["same_head_unverified"] == [ids["b.py"]]


def test_verified_same_head_with_evidence_for_every_absent_finding_is_complete():
    previous = _same_head_state_with_two_active()
    ids = _ids_by_path(previous)

    result = reconcile_review_findings(
        previous, [], allow_resolution=True, head_sha="head-1", verified_same_head=True,
        same_head_evidence={ids["app.py"]: "quoted-code-absent", ids["b.py"]: "anchor-symbol-absent"},
    )

    assert result.resolved_ids == tuple(sorted((ids["app.py"], ids["b.py"])))
    assert result.unverified_ids == ()
    assert result.incomplete is False
    assert result.state["last_run"]["complete"] is True
    assert result.state["last_run"]["kind"] == "full"
    assert "same_head_unverified" not in result.state["last_run"]


def test_verified_same_head_requires_a_complete_review_to_resolve():
    previous = _same_head_state_with_two_active()
    ids = _ids_by_path(previous)

    result = reconcile_review_findings(
        previous, [], allow_resolution=False, head_sha="head-1",
        verified_same_head=True, same_head_evidence={ids["app.py"]: "quoted-code-absent"},
    )

    assert result.resolved_ids == ()
    assert result.incomplete is False
    assert result.state["last_run"]["complete"] is False
    assert all(item["state"] == "ACTIVE" for item in result.state["findings"])


def test_verified_same_head_keeps_a_still_reported_finding_active():
    previous = _same_head_state_with_two_active()
    ids = _ids_by_path(previous)

    result = reconcile_review_findings(
        previous, [_app_finding()], allow_resolution=True, head_sha="head-1",
        verified_same_head=True, same_head_evidence={ids["app.py"]: "quoted-code-absent"},
    )

    records = {item["finding_id"]: item for item in result.state["findings"]}
    assert records[ids["app.py"]]["state"] == "ACTIVE"
    assert records[ids["b.py"]]["state"] == "ACTIVE"
    assert result.resolved_ids == ()
    assert result.unverified_ids == (ids["b.py"],)


def test_verified_same_head_evidence_does_not_override_ambiguity():
    previous = _same_head_state_with_two_active()
    ids = _ids_by_path(previous)
    # A pre-anchor duplicate of the app.py finding makes the match ambiguous.
    previous["findings"].append({
        "finding_id": "legacy-dup", "state": "ACTIVE", "path": "app.py",
        "body": "The lock is never released.", "line_start": 2, "line_end": 2,
    })

    result = reconcile_review_findings(
        previous, [_app_finding()], allow_resolution=True, head_sha="head-1",
        verified_same_head=True,
        same_head_evidence={ids["app.py"]: "quoted-code-absent", ids["b.py"]: "anchor-symbol-absent"},
    )

    assert result.resolved_ids == ()
    assert result.incomplete is True
    assert all(item["state"] == "ACTIVE" for item in result.state["findings"])


def test_absence_evidence_checker():
    from pr_agent.algo.types import FilePatchInfo

    def diff(head, patch=""):
        return FilePatchInfo(base_file="", head_file=head, patch=patch, filename="app.py")

    def record(**extra):
        return {"finding_id": "x", "state": "ACTIVE", "path": "app.py",
                "body": "b", "line_start": 2, "line_end": 3, **extra}

    head = "def save():\n    lock.acquire()\n    return value\n"
    # Quoted defective code present at the anchor and elsewhere -> no evidence.
    assert same_head_absence_evidence(record(existing_code="    lock.acquire()\n    return value"), diff(head)) is None
    assert same_head_absence_evidence(record(existing_code="    return value"), diff(head)) is None
    # Quoted code that never existed in the file -> positive evidence.
    assert same_head_absence_evidence(record(existing_code="    lock.release()"), diff(head)) == "quoted-code-absent"
    # Anchor symbol present / absent.
    assert same_head_absence_evidence(record(anchor_symbol="save"), diff(head)) is None
    assert same_head_absence_evidence(record(anchor_symbol="load"), diff(head)) == "anchor-symbol-absent"
    # No code or symbol evidence: only an anchor range past the end of the file counts.
    assert same_head_absence_evidence(record(), diff(head)) is None
    assert same_head_absence_evidence(record(line_start=20, line_end=21), diff(head)) == "anchor-range-missing"
    # Patch-only or partial file content never yields absence evidence.
    patch = "+\n@@ -1,2 +1,3 @@\n+def save():\n+    lock.release()\n"
    assert same_head_absence_evidence(record(existing_code="    lock.release()"), diff("", patch)) is None
    assert same_head_absence_evidence(record(existing_code="    lock.acquire()"), diff("", patch)) is None
    partial = FilePatchInfo(base_file="", head_file="def save():\n", patch="", filename="app.py",
                            head_file_is_complete=False)
    assert same_head_absence_evidence(record(existing_code="    lock.acquire()"), partial) is None
    assert same_head_absence_evidence(record(anchor_symbol="load"), partial) is None
    # Missing or unreadable file content gives no evidence.
    assert same_head_absence_evidence(record(existing_code="x"), None) is None
    broken = FilePatchInfo(base_file="", head_file="def save():\n", patch="", filename="app.py",
                           content_fetch_failed=True)
    assert same_head_absence_evidence(record(existing_code="x"), broken) is None
    # Oversized symbols and quoted code are not compiled into the evidence check.
    assert same_head_absence_evidence(record(anchor_symbol="x" * 201), diff(head)) is None
    assert same_head_absence_evidence(record(existing_code="y" * 4001), diff(head)) is None


def test_codex_repro_symbol_casing_present_is_not_absent():
    from pr_agent.algo.types import FilePatchInfo

    finding = normalize_finding({
        "path": "app.py", "body": "The cache result is not checked.", "line_start": 1, "line_end": 2,
        "anchor_symbol": "readCache", "anchor_rule": "unchecked-lookup", "anchor_cause": "cache lookup may be None",
    })
    assert finding["anchor_symbol"] == "readcache"
    present = FilePatchInfo(base_file="", head_file="def readCache():\n    return 1\n", patch="",
                            filename="app.py")
    assert same_head_absence_evidence(finding, present) is None
    absent = FilePatchInfo(base_file="", head_file="def load():\n    return 1\n", patch="", filename="app.py")
    assert same_head_absence_evidence(finding, absent) == "anchor-symbol-absent"


def test_codex_repro_incomplete_source_never_yields_absence_evidence():
    from pr_agent.algo.types import FilePatchInfo

    quoted = {"finding_id": "x", "state": "ACTIVE", "path": "app.py", "body": "b",
              "line_start": 10, "line_end": 10, "existing_code": "def bug():"}
    symbol = {"finding_id": "y", "state": "ACTIVE", "path": "app.py", "body": "b",
              "line_start": 10, "line_end": 10, "anchor_symbol": "bug"}
    patch_only = FilePatchInfo(base_file="", head_file="", patch="@@ -100 +100 @@\n-old\n+new\n", filename="app.py")
    partial = FilePatchInfo(base_file="", head_file="def other():\n    pass\n",
                            patch="@@ -100 +100 @@\n-old\n+new\n", filename="app.py",
                            head_file_is_complete=False)
    for record, diff_file in ((quoted, patch_only), (quoted, partial), (symbol, patch_only), (symbol, partial)):
        assert same_head_absence_evidence(record, diff_file) is None


def _colliding_findings():
    return [
        {"path": "app.py", "body": "first class lookup unchecked", "line_start": 10, "line_end": 10,
         "anchor_symbol": "__init__", "anchor_rule": "unchecked", "anchor_cause": "lookup may be None"},
        {"path": "app.py", "body": "second class lookup unchecked", "line_start": 60, "line_end": 60,
         "anchor_symbol": "__init__", "anchor_rule": "unchecked", "anchor_cause": "lookup may be None"},
    ]


def test_codex_repro_anchor_tuple_collision_keeps_both_findings():
    first, second = _colliding_findings()
    base_id = normalize_finding(first)["finding_id"]
    assert base_id == normalize_finding(second)["finding_id"]

    normalized = normalize_findings([first, second])
    assert len(normalized) == 2
    id_by_line = {item["line_start"]: item["finding_id"] for item in normalized}
    assert len(set(id_by_line.values())) == 2
    assert base_id not in id_by_line.values()
    assert all(item["anchor_base_id"] == base_id for item in normalized)

    run1 = reconcile_review_findings(None, [first, second], allow_resolution=False, head_sha="head-1")
    assert len(run1.state["findings"]) == 2
    assert {item["state"] for item in run1.state["findings"]} == {"ACTIVE"}
    assert parse_review_state(f"review\n{serialize_review_state(run1.state)}").valid is True

    reworded = [dict(first, body="reworded first"), dict(second, body="reworded second")]
    run2 = reconcile_review_findings(run1.state, reworded, allow_resolution=True, head_sha="head-2")
    assert {item["finding_id"] for item in run2.state["findings"]} == set(id_by_line.values())
    assert run2.resolved_ids == ()
    assert {item["state"] for item in run2.state["findings"]} == {"ACTIVE"}

    # Only the second location is reported on a new head: it keeps its identity through the
    # shared anchor tuple plus its location, while the first is resolved as absent.
    run3 = reconcile_review_findings(
        run2.state, [dict(second, body="reworded second again")], allow_resolution=True, head_sha="head-3",
    )
    by_line = {item["line_start"]: item for item in run3.state["findings"]}
    assert by_line[60]["state"] == "ACTIVE"
    assert by_line[60]["finding_id"] == id_by_line[60]
    assert by_line[10]["state"] == "RESOLVED"
    assert run3.resolved_ids == (id_by_line[10],)


def test_deleted_file_resolves_active_finding_on_recorded_deletion_evidence():
    previous = reconcile_review_findings(
        None,
        [{"path": "gone.py", "body": "Deleted file defect.", "line_start": 3, "line_end": 3},
         {"path": "kept.py", "body": "Kept file defect.", "line_start": 4, "line_end": 4}],
        allow_resolution=False, head_sha="head-1",
    ).state
    ids = _ids_by_path(previous)

    result = reconcile_review_findings(
        previous, [], allow_resolution=False, deleted_files=["gone.py"], head_sha="head-2",
        timestamp="2026-01-01T00:02:00Z",
    )

    records = {item["finding_id"]: item for item in result.state["findings"]}
    assert records[ids["gone.py"]]["state"] == "RESOLVED"
    assert records[ids["gone.py"]]["resolution_evidence"] == "file-deleted"
    assert records[ids["gone.py"]]["resolved_head_sha"] == "head-2"
    assert records[ids["kept.py"]]["state"] == "ACTIVE"
    assert result.resolved_ids == (ids["gone.py"],)
    assert result.state["last_run"]["deleted_files"] == ["gone.py"]
    assert result.state["last_run"]["excluded_files"] == []


def test_deleted_file_resolution_holds_on_the_same_head_too():
    previous = reconcile_review_findings(
        None, [{"path": "gone.py", "body": "Deleted file defect.", "line_start": 3, "line_end": 3}],
        allow_resolution=True, head_sha="head-1",
    ).state
    finding_id = previous["findings"][0]["finding_id"]

    result = reconcile_review_findings(
        previous, [], allow_resolution=False, deleted_files=["./gone.py"], head_sha="head-1",
        verified_same_head=True,
    )

    record = result.state["findings"][0]
    assert record["state"] == "RESOLVED"
    assert record["resolution_evidence"] == "file-deleted"
    assert result.resolved_ids == (finding_id,)


def test_deleted_file_does_not_resolve_a_finding_still_reported_now():
    previous = reconcile_review_findings(
        None, [{"path": "gone.py", "body": "Deleted file defect.", "line_start": 3, "line_end": 3}],
        allow_resolution=False, head_sha="head-1",
    ).state

    result = reconcile_review_findings(
        previous, [{"path": "gone.py", "body": "Deleted file defect.", "line_start": 3, "line_end": 3}],
        allow_resolution=False, deleted_files=["gone.py"], head_sha="head-2",
    )

    record = result.state["findings"][0]
    assert record["state"] == "ACTIVE"
    assert result.resolved_ids == ()
    assert result.state["last_run"]["deleted_files"] == ["gone.py"]


def test_deletions_do_not_block_or_mark_a_complete_review_incomplete():
    previous = reconcile_review_findings(
        None,
        [{"path": "gone.py", "body": "Deleted file defect.", "line_start": 3, "line_end": 3},
         {"path": "fixed.py", "body": "Fixed defect.", "line_start": 4, "line_end": 4}],
        allow_resolution=False, head_sha="head-1",
    ).state

    result = reconcile_review_findings(
        previous, [], allow_resolution=True, deleted_files=["gone.py"], head_sha="head-2",
        excluded_files=[], timestamp="2026-01-01T00:02:00Z",
    )

    assert result.incomplete is False
    assert result.state["last_run"]["complete"] is True
    assert result.state["last_run"]["kind"] == "full"
    assert result.state["last_run"]["deleted_files"] == ["gone.py"]
    assert result.state["last_run"]["excluded_files"] == []
    assert len(result.resolved_ids) == 2
    records = {item["path"]: item for item in result.state["findings"]}
    assert records["gone.py"]["resolution_evidence"] == "file-deleted"
    assert "resolution_evidence" not in records["fixed.py"]


def test_verified_same_head_rejects_unknown_evidence_labels():
    previous = _same_head_state_with_two_active()
    ids = _ids_by_path(previous)

    rejected = reconcile_review_findings(
        previous, [], allow_resolution=True, head_sha="head-1", verified_same_head=True,
        same_head_evidence={ids["app.py"]: "the model did not repeat it", ids["b.py"]: "file-deleted"},
    )

    assert rejected.resolved_ids == ()
    assert rejected.unverified_ids == tuple(sorted((ids["app.py"], ids["b.py"])))
    assert rejected.incomplete is True
    assert all(item["state"] == "ACTIVE" for item in rejected.state["findings"])

    accepted = reconcile_review_findings(
        previous, [], allow_resolution=True, head_sha="head-1", verified_same_head=True,
        same_head_evidence={ids["app.py"]: "quoted-code-absent", ids["b.py"]: "anchor-range-missing"},
    )
    assert len(accepted.resolved_ids) == 2


def test_codex_repro_changed_anchors_identical_prose_keeps_identity_consistent():
    def finding(body="The lock is never released.", rule="unreleased-lock"):
        return {"body": body, "path": "app.py", "line_start": 10, "line_end": 10,
                "anchor_symbol": "_save", "anchor_rule": rule,
                "anchor_cause": "lock acquired without release"}

    state1 = reconcile_review_findings(
        None, [finding()], allow_resolution=False, head_sha="head-1",
    ).state
    old_id = state1["findings"][0]["finding_id"]
    drifted = finding(rule="lock-not-released")
    drifted_id = normalize_finding(drifted)["finding_id"]
    assert drifted_id != old_id

    state2 = reconcile_review_findings(
        state1, [drifted], allow_resolution=False, head_sha="head-1",
    ).state
    records2 = {record["finding_id"]: record for record in state2["findings"]}
    assert set(records2) == {old_id, drifted_id}
    for record in state2["findings"]:
        assert normalize_finding(record)["finding_id"] == record["finding_id"]
    assert parse_review_state(f"review\n{serialize_review_state(state2)}").valid is True

    reworded = finding(body="Lock is never released on the error path.", rule="lock-not-released")
    state3 = reconcile_review_findings(
        state2, [reworded], allow_resolution=False, head_sha="head-1",
    ).state
    drifted_records = [record for record in state3["findings"] if record["finding_id"] == drifted_id]
    assert len(drifted_records) == 1
    assert drifted_records[0]["body"] == "Lock is never released on the error path."
    assert all(normalize_finding(record)["finding_id"] == record["finding_id"] for record in state3["findings"])

    state4 = reconcile_review_findings(
        state2, [reworded], allow_resolution=True, head_sha="head-2",
    ).state
    records4 = {record["finding_id"]: record for record in state4["findings"]}
    assert records4[drifted_id]["state"] == "ACTIVE"
    assert records4[old_id]["state"] == "RESOLVED"
    assert [record["finding_id"] for record in state4["findings"] if record["state"] == "ACTIVE"] == [drifted_id]


def test_state_validation_rejects_anchor_id_mismatch():
    state = reconcile_review_findings(
        None, [_anchored()], allow_resolution=False, head_sha="head-1",
    ).state
    bad = json.loads(json.dumps(state))
    bad["findings"][0]["anchor_rule"] = "other-rule"
    parsed = parse_review_state(f"<!-- pr-agent-review-state:v1\n{json.dumps(bad)}\n-->")
    assert parsed.present is True
    assert parsed.valid is False


def test_codex_repro_anchor_collision_exact_location_preferred_over_tolerance():
    def collision(line, body):
        return {"path": "app.py", "body": body, "line_start": line, "line_end": line,
                "anchor_symbol": "__init__", "anchor_rule": "unchecked", "anchor_cause": "lookup may be None"}

    first, second = collision(10, "first class lookup"), collision(12, "second class lookup")
    run1 = reconcile_review_findings(None, [first, second], allow_resolution=False, head_sha="head-1")
    ids = {item["line_start"]: item["finding_id"] for item in run1.state["findings"]}
    assert len(set(ids.values())) == 2

    # Only the line-10 defect is reported; the line-12 record is within tolerance but is a
    # distinct location, so the exact quoted location wins and the absent record resolves.
    run2 = reconcile_review_findings(
        run1.state, [dict(first, body="first reworded")], allow_resolution=True, head_sha="head-2",
    )
    records = {item["finding_id"]: item for item in run2.state["findings"]}
    assert records[ids[10]]["state"] == "ACTIVE"
    assert records[ids[10]]["body"] == "first reworded"
    assert records[ids[12]]["state"] == "RESOLVED"
    assert run2.ambiguous_ids == ()
    assert run2.incomplete is False


def test_codex_repro_near_collision_both_reported_not_ambiguous():
    def collision(line, body):
        return {"path": "app.py", "body": body, "line_start": line, "line_end": line,
                "anchor_symbol": "__init__", "anchor_rule": "unchecked", "anchor_cause": "lookup may be None"}

    first, second = collision(10, "first class lookup"), collision(12, "second class lookup")
    run1 = reconcile_review_findings(None, [first, second], allow_resolution=False, head_sha="h1")
    ids = {item["line_start"]: item["finding_id"] for item in run1.state["findings"]}
    assert len(set(ids.values())) == 2

    # Both colliding findings re-reported with reworded prose on the next head: each keeps its
    # own exact id, bodies update, nothing is ambiguous and the state stays valid.
    run2 = reconcile_review_findings(
        run1.state,
        [dict(first, body="first reworded"), dict(second, body="second reworded")],
        allow_resolution=True, head_sha="h2",
    )
    records = {item["finding_id"]: item for item in run2.state["findings"]}
    assert records[ids[10]]["body"] == "first reworded"
    assert records[ids[12]]["body"] == "second reworded"
    assert {item["state"] for item in run2.state["findings"]} == {"ACTIVE"}
    assert run2.resolved_ids == ()
    assert run2.ambiguous_ids == ()
    assert run2.incomplete is False
    assert parse_review_state(f"review\n\n{serialize_review_state(run2.state)}").valid is True

    # Both present again on the same head: no reopening, no resolution, no ambiguity.
    run3 = reconcile_review_findings(
        run2.state,
        [dict(first, body="first again"), dict(second, body="second again")],
        allow_resolution=True, head_sha="h2",
    )
    assert run3.resolved_ids == ()
    assert run3.ambiguous_ids == ()
    assert run3.incomplete is False
    assert {item["state"] for item in run3.state["findings"]} == {"ACTIVE"}

    # Only line 10 reported on another head: line 10 stays active, line 12 resolves.
    run4 = reconcile_review_findings(
        run2.state, [dict(first, body="first again")], allow_resolution=True, head_sha="h3",
    )
    records4 = {item["finding_id"]: item for item in run4.state["findings"]}
    assert records4[ids[10]]["state"] == "ACTIVE"
    assert records4[ids[12]]["state"] == "RESOLVED"
    assert run4.ambiguous_ids == ()
    assert run4.incomplete is False

    # A line-11 finding is near both, exact to neither: ambiguous and resolves nothing.
    run5 = reconcile_review_findings(
        run2.state, [collision(11, "only line eleven")], allow_resolution=True, head_sha="h3",
    )
    current_id = normalize_finding(collision(11, "only line eleven"))["finding_id"]
    records5 = {item["finding_id"]: item for item in run5.state["findings"]}
    assert run5.ambiguous_ids == (current_id,)
    assert run5.resolved_ids == ()
    assert run5.incomplete is True
    assert records5[ids[10]]["state"] == "ACTIVE"
    assert records5[ids[12]]["state"] == "ACTIVE"


def _anchored_at(line, body="Lock held on return"):
    return {
        "path": "app.py",
        "body": body,
        "line_start": line,
        "line_end": line + 1,
        "anchor_symbol": "save",
        "anchor_rule": "missing-release",
        "anchor_cause": "lock acquired without release",
        "existing_code": "    lock.acquire()\n    return value",
    }


def _seed_legacy_prose_collision(order=(10, 13, 100), include_legacy=True):
    records = {
        10: _anchored_at(10, "Different prose"),
        13: _anchored_at(13, "Other prose"),
        100: {"path": "app.py", "body": "Lock held on return", "line_start": 100, "line_end": 101},
    }
    selected = [records[line] for line in order if line != 100 or include_legacy]
    return reconcile_review_findings(None, selected, allow_resolution=False, head_sha="a").state


def test_legacy_prose_does_not_suppress_near_anchored_candidates():
    current = _anchored_at(11)
    current_id = normalize_finding(current)["finding_id"]

    for include_legacy in (True, False):
        seed = _seed_legacy_prose_collision(include_legacy=include_legacy)
        parsed = parse_review_state("review\n\n" + serialize_review_state(seed))
        assert parsed.valid is True

        run = reconcile_review_findings(
            parsed.state, [current], allow_resolution=True, head_sha="b",
        )

        assert run.incomplete is True
        assert run.ambiguous_ids == (current_id,)
        assert run.resolved_ids == ()
        assert run.migrated_ids == ()
        states = {item["line_start"]: item["state"] for item in run.state["findings"]}
        assert states[10] == "ACTIVE"
        assert states[13] == "ACTIVE"
        assert states[11] == "ACTIVE"
        if include_legacy:
            assert states[100] == "ACTIVE"
        else:
            assert 100 not in states
        assert parse_review_state("review\n\n" + serialize_review_state(run.state)).valid is True


def test_legacy_prose_collision_ambiguity_is_order_independent():
    current = _anchored_at(11)
    current_id = normalize_finding(current)["finding_id"]

    for order in permutations((10, 13, 100)):
        seed = _seed_legacy_prose_collision(order=order, include_legacy=True)
        parsed = parse_review_state("review\n\n" + serialize_review_state(seed))
        assert parsed.valid is True

        run = reconcile_review_findings(
            parsed.state, [current], allow_resolution=True, head_sha="b",
        )

        assert run.incomplete is True
        assert run.ambiguous_ids == (current_id,)
        assert run.resolved_ids == ()
        states = {item["line_start"]: item["state"] for item in run.state["findings"]}
        assert states[10] == "ACTIVE"
        assert states[13] == "ACTIVE"
        assert states[100] == "ACTIVE"


def test_legacy_location_alone_does_not_suppress_near_anchored_candidates():
    seed = reconcile_review_findings(
        None,
        [
            _anchored_at(10, "Different prose"),
            _anchored_at(13, "Other prose"),
            {"path": "app.py", "body": "Unrelated old note", "line_start": 11, "line_end": 12},
        ],
        allow_resolution=False, head_sha="a",
    ).state
    current = _anchored_at(11)
    current_id = normalize_finding(current)["finding_id"]

    run = reconcile_review_findings(seed, [current], allow_resolution=True, head_sha="b")

    assert run.incomplete is True
    assert run.ambiguous_ids == (current_id,)
    assert run.resolved_ids == ()
    states = {item["line_start"]: item["state"] for item in run.state["findings"]}
    assert states[10] == "ACTIVE"
    assert states[13] == "ACTIVE"
    assert states[11] == "ACTIVE"


def test_legacy_only_prose_match_still_migrates_to_anchor_identity():
    legacy = {"path": "app.py", "body": "Lock held on return", "line_start": 2, "line_end": 2}
    state = reconcile_review_findings(None, [legacy], allow_resolution=False, head_sha="a").state
    old_id = state["findings"][0]["finding_id"]
    current = _anchored_at(2)

    run = reconcile_review_findings(state, [current], allow_resolution=True, head_sha="b")

    assert run.incomplete is False
    assert run.resolved_ids == ()
    assert len(run.state["findings"]) == 1
    record = run.state["findings"][0]
    assert record["finding_id"] == normalize_finding(current)["finding_id"]
    assert record["migrated_from"] == old_id
    assert record["state"] == "ACTIVE"


def test_exact_anchored_range_and_identity_controls_still_suppress_near_candidates():
    seed = reconcile_review_findings(
        None, [_anchored_at(10, "First prose"), _anchored_at(13, "Second prose")],
        allow_resolution=False, head_sha="a",
    ).state

    # Exact anchored range for line 10: line 13, near but not reported, resolves normally.
    exact = reconcile_review_findings(
        seed, [_anchored_at(10, "Exact reword")], allow_resolution=True, head_sha="b",
    )
    assert exact.incomplete is False
    assert exact.ambiguous_ids == ()
    exact_states = {item["line_start"]: item for item in exact.state["findings"]}
    assert exact_states[10]["state"] == "ACTIVE"
    assert exact_states[10]["body"] == "Exact reword"
    assert exact_states[13]["state"] == "RESOLVED"

    # Both nearby findings re-reported reworded, in either order: each exact anchored identity
    # suppresses the other's near candidate and both update without ambiguity.
    for order in permutations((10, 13)):
        current = [_anchored_at(line, f"Reword {line}") for line in order]
        run = reconcile_review_findings(seed, current, allow_resolution=True, head_sha="b")
        assert run.incomplete is False
        assert run.ambiguous_ids == ()
        assert run.resolved_ids == ()
        records = {item["line_start"]: item for item in run.state["findings"]}
        assert records[10]["state"] == "ACTIVE"
        assert records[10]["body"] == "Reword 10"
        assert records[13]["state"] == "ACTIVE"
        assert records[13]["body"] == "Reword 13"
