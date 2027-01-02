"""Full-path regression: an incomplete finding state vetoes automatic approval (CX-35).

Drives the real PRReviewer._run_review path with a stubbed provider and model
prediction: real verdict computation, real finding-state reconciliation, real
publication and the real auto_approve_logic/approval_allowed gate. No model or
network call is made.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pr_agent.algo.comment_identity import PRReviewHeader
from pr_agent.algo.review_finding_state import (
    parse_review_state,
    reconcile_review_findings,
    serialize_review_state,
)
from pr_agent.algo.run_details import init_run_details
from pr_agent.algo.types import FilePatchInfo
from pr_agent.commands import pr_reviewer as pr_reviewer_module
from pr_agent.commands.pr_reviewer import PRReviewer
from pr_agent.config_loader import get_settings

HEAD = "h1"


def finding(line, body="Lock held on return"):
    return {
        "path": "app.py",
        "body": body,
        "anchor_symbol": "save",
        "anchor_rule": "missing-release",
        "anchor_cause": "lock acquired without release",
        "line_start": line,
        "line_end": line + 1,
        "existing_code": "    lock.acquire()\n    return value",
    }


def issue(line, body="Lock held on return"):
    return {
        "relevant_file": "app.py",
        "issue_header": "Possible Issue",
        "issue_content": body,
        "start_line": line,
        "end_line": line + 1,
        "existing_code": "    lock.acquire()\n    return value",
        "anchor_symbol": "save",
        "anchor_rule": "missing-release",
        "anchor_cause": "lock acquired without release",
    }


class Provider:
    """In-memory provider exposing only the surface the review run needs."""

    def __init__(self, previous_state, content, comment_body=None):
        body = comment_body if comment_body is not None else (
            f"{PRReviewHeader.REGULAR.value} \U0001f50d\n\nold review\n\n"
            f"{serialize_review_state(previous_state)}"
        )
        self.comments = [SimpleNamespace(body=body, user=SimpleNamespace(login="agent"))]
        self.last_commit_id = HEAD
        self.max_comment_chars = 65000
        self.file = FilePatchInfo(
            base_file="",
            head_file=content,
            patch="",
            filename="app.py",
            num_plus_lines=3,
            num_minus_lines=1,
        )
        self.approvals = []
        self.revocations = []
        self.published = []
        self.edited = []
        self.removed = []
        self.merge_statuses = []
        self.structured = []

    def get_files(self):
        return ["app.py"]

    def get_diff_files(self):
        return [self.file]

    def get_verdict_diff_files(self):
        return [self.file]

    def supports_review_comment_identity(self):
        return True

    def should_publish_review_as_thread(self):
        return False

    def supports_review_finding_state(self):
        return True

    def is_supported(self, capability):
        return capability == "get_issue_comments"

    def is_comment_authored_by_pr_agent(self, comment):
        return True

    def get_issue_comments(self):
        return list(self.comments)

    def get_issue_comments_newest_first(self):
        return list(self.comments)

    def get_latest_commit_url(self):
        return "https://example.test/commit/1"

    def get_comment_url(self, comment):
        return "https://example.test/comment/1"

    def get_line_link(self, *args, **kwargs):
        return "https://example.test/app.py"

    def edit_comment(self, comment, body):
        comment.body = body
        self.edited.append((comment, body))
        return True

    def remove_comment(self, comment):
        self.removed.append(comment)

    def publish_comment(self, body, is_temporary=False, **kwargs):
        body = str(body)
        result = SimpleNamespace(
            id=len(self.published) + 1,
            body=body,
            user=SimpleNamespace(login="agent"),
        )
        self.published.append((body, is_temporary, kwargs))
        return result

    def publish_persistent_comment_full(self, body, **kwargs):
        self.edited.append((self.comments[0], body))
        self.comments[0].body = body
        return self.comments[0]

    def get_head_ci_status(self):
        return "passed"

    def is_head_stale_against_base(self):
        return False

    def are_all_authors_human(self):
        return True

    def auto_approve(self, body=""):
        self.approvals.append(body)
        return True

    def revoke_auto_approval(self, body=""):
        self.revocations.append(body)
        return True

    def publish_merge_recommendation_status(self, recommendation):
        self.merge_statuses.append(recommendation)
        return True

    def publish_structured_review(self, data):
        self.structured.append(data)


def make_reviewer(provider):
    reviewer = PRReviewer.__new__(PRReviewer)
    reviewer.git_provider = provider
    reviewer.pr_url = "https://example.test/pull/1"
    reviewer.incremental = SimpleNamespace(is_incremental=False)
    reviewer.remaining_files_list = []
    reviewer.partial_files_list = []
    reviewer.vars = {"require_merge_recommendation": True, "num_max_findings": 5}
    reviewer.prediction = None
    reviewer.prediction_data = None
    reviewer._review_state_result = None
    reviewer._review_state_blocked = False
    reviewer._review_state_block_reason = None
    reviewer._review_state_preserved = False
    reviewer.verified_same_head = True
    reviewer.review_chunk_count = 1
    reviewer.review_failed_chunk_count = 0
    reviewer.low_confidence_filtered_count = 0
    reviewer.review_all_issues = None
    reviewer.review_chunk_hit_limit = None
    reviewer._review_commit = None
    reviewer._review_fingerprint = ""
    reviewer._deferred_commit_messages = False
    reviewer._review_deleted_files = []
    return reviewer


def _configure(monkeypatch):
    settings = get_settings()
    monkeypatch.setitem(settings.config, "publish_output", True)
    monkeypatch.setitem(settings.config, "is_auto_command", False)
    monkeypatch.setitem(settings.config, "enable_auto_approval", True)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_comment", True)
    monkeypatch.setitem(settings.pr_reviewer, "persistent_finding_state", True)
    monkeypatch.setitem(settings.pr_reviewer, "require_merge_recommendation", True)
    monkeypatch.setitem(settings.pr_reviewer, "inline_key_issues", False)
    monkeypatch.setitem(settings.pr_reviewer, "publish_output_no_suggestions", True)
    monkeypatch.setitem(settings.pr_reviewer, "publish_merge_recommendation_status", True)
    monkeypatch.setitem(settings.pr_reviewer, "require_ticket_analysis_review", False)


def _prediction(risk, recommendation, issues=()):
    lines = [
        "review:",
        "  summary: No issues found." if not issues else "  summary: Findings reported.",
        "  key_issues_to_review:" if issues else "  key_issues_to_review: []",
    ]
    for item in issues:
        lines.extend([
            f"    - relevant_file: {item['relevant_file']}",
            f"      issue_header: {item['issue_header']}",
            f"      issue_content: {item['issue_content']}",
            f"      start_line: {item['start_line']}",
            f"      end_line: {item['end_line']}",
            "      existing_code: |",
            *(f"        {code_line}" for code_line in item["existing_code"].splitlines()),
            f"      anchor_symbol: {item['anchor_symbol']}",
            f"      anchor_rule: {item['anchor_rule']}",
            f"      anchor_cause: {item['anchor_cause']}",
        ])
    lines.extend([
        f"  risk_level: {risk}",
        f"  merge_recommendation: {recommendation}",
    ])
    return "\n".join(lines) + "\n"


async def _run_case(monkeypatch, provider, risk="low", recommendation="no_concerns_found", issues=(),
                    limit=None, verified_same_head=True, revoke=None):
    _configure(monkeypatch)
    if limit is not None:
        provider.max_comment_chars = limit
    if revoke is not None:
        provider.revoke_auto_approval = revoke
    reviewer = make_reviewer(provider)
    reviewer.verified_same_head = verified_same_head
    prediction = _prediction(risk, recommendation, issues)

    async def fake_prepare(model):
        reviewer.prediction = prediction

    async def fake_retry(prepare_fn, model_type=None, git_provider=None):
        await prepare_fn("mock-model")
        reviewer.prediction = prediction

    async def fake_extract(*args, **kwargs):
        return None

    reviewer._prepare_prediction = fake_prepare
    init_run_details()
    with (
        patch.object(pr_reviewer_module, "retry_with_fallback_models", fake_retry),
        patch.object(pr_reviewer_module, "extract_and_cache_pr_tickets", fake_extract),
        patch.object(pr_reviewer_module, "write_review_json_output", lambda *a, **k: None),
    ):
        await reviewer._run_review()
    return reviewer


def _published_state(provider):
    parsed = parse_review_state(provider.comments[0].body)
    assert parsed.valid and parsed.state is not None
    return parsed.state


@pytest.mark.asyncio
async def test_same_head_unchanged_quote_blocks_approval_and_withdraws(monkeypatch):
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    finding_id = previous["findings"][0]["finding_id"]
    content = "def save():\n    lock.acquire()\n    return value\n"
    provider = Provider(previous, content)

    reviewer = await _run_case(monkeypatch, provider, risk="low", recommendation="no_concerns_found")

    result = reviewer._review_state_result
    assert result is not None and result.incomplete is True
    record = result.state["findings"][0]
    assert record["finding_id"] == finding_id
    assert record["state"] == "ACTIVE"
    assert record["existing_code"] == "    lock.acquire()\n    return value"
    # Published verdict, status check and approval all read the same incomplete state.
    assert reviewer._merge_recommendation_status == "needs_review"
    assert provider.merge_statuses == ["needs_review"]
    assert provider.approvals == []
    assert len(provider.revocations) == 2  # new-review withdrawal + refusal to approve
    assert "incomplete" in provider.revocations[-1]
    # The canonical review keeps the finding and explains the failed state check.
    body = provider.comments[0].body
    assert "Review finding state" in body
    assert "incomplete" in body.lower()
    published_state = _published_state(provider)
    assert published_state["findings"][0]["finding_id"] == finding_id
    assert published_state["findings"][0]["state"] == "ACTIVE"
    assert published_state["last_run"]["complete"] is False
    assert reviewer._review_done is True


@pytest.mark.asyncio
async def test_ambiguous_finding_state_blocks_approval_and_preserves_findings(monkeypatch):
    previous = reconcile_review_findings(
        None, [finding(10, "First lookup"), finding(12, "Second lookup")],
        allow_resolution=False, head_sha=HEAD,
    ).state
    previous_ids = {item["finding_id"] for item in previous["findings"]}
    assert len(previous_ids) == 2
    content = "def save():\n    lock.acquire()\n    return value\n"
    provider = Provider(previous, content)

    reviewer = await _run_case(
        monkeypatch, provider, risk="low", recommendation="no_concerns_found",
        issues=(issue(11, "Near both lookups"),),
    )

    result = reviewer._review_state_result
    assert result is not None and result.incomplete is True
    assert result.ambiguous_ids
    assert provider.approvals == []
    assert len(provider.revocations) == 2
    assert "incomplete" in provider.revocations[-1]
    assert reviewer._merge_recommendation_status == "needs_review"
    assert provider.merge_statuses == ["needs_review"]
    published_state = _published_state(provider)
    records = {item["finding_id"]: item for item in published_state["findings"]}
    assert previous_ids <= set(records)
    assert all(records[finding_id]["state"] == "ACTIVE" for finding_id in previous_ids)
    assert published_state["last_run"]["ambiguous_matches"]


@pytest.mark.asyncio
async def test_legacy_prose_near_collision_blocks_approval_and_preserves_findings(monkeypatch):
    previous = reconcile_review_findings(
        None,
        [
            dict(finding(10), body="Different prose"),
            dict(finding(13), body="Other prose"),
            {"path": "app.py", "body": "Lock held on return", "line_start": 100, "line_end": 101},
        ],
        allow_resolution=False, head_sha=HEAD,
    ).state
    content = "def save():\n    lock.acquire()\n    return value\n"
    provider = Provider(previous, content)

    reviewer = await _run_case(
        monkeypatch, provider, risk="low", recommendation="no_concerns_found",
        issues=(issue(11),),
    )

    result = reviewer._review_state_result
    assert result is not None and result.incomplete is True
    assert result.ambiguous_ids
    assert result.resolved_ids == ()
    assert reviewer._merge_recommendation_status == "needs_review"
    assert provider.merge_statuses == ["needs_review"]
    assert provider.approvals == []
    assert len(provider.revocations) == 2
    assert "incomplete" in provider.revocations[-1]
    published_state = _published_state(provider)
    states = {item["line_start"]: item["state"] for item in published_state["findings"]}
    assert states[10] == "ACTIVE"
    assert states[13] == "ACTIVE"
    assert states[100] == "ACTIVE"


@pytest.mark.asyncio
async def test_clean_resolved_same_head_still_approves(monkeypatch):
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    finding_id = previous["findings"][0]["finding_id"]
    content = "def save():\n    return 2\n"
    provider = Provider(previous, content)

    reviewer = await _run_case(monkeypatch, provider, risk="low", recommendation="no_concerns_found")

    result = reviewer._review_state_result
    assert result is not None
    assert result.incomplete is False
    assert result.resolved_ids == (finding_id,)
    assert result.state["findings"][0]["state"] == "RESOLVED"
    assert reviewer._merge_recommendation_status == "no_concerns_found"
    assert provider.merge_statuses == ["no_concerns_found"]
    assert len(provider.approvals) == 1
    assert "no_concerns_found" in provider.approvals[0]
    assert len(provider.revocations) == 1  # only the start-of-review withdrawal


@pytest.mark.asyncio
async def test_high_risk_clean_state_still_refuses(monkeypatch):
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    content = "def save():\n    return 2\n"
    provider = Provider(previous, content)

    reviewer = await _run_case(monkeypatch, provider, risk="high", recommendation="no_concerns_found")

    result = reviewer._review_state_result
    assert result is not None and result.incomplete is False
    assert reviewer._merge_recommendation_status == "changes_required"
    assert provider.merge_statuses == ["changes_required"]
    assert provider.approvals == []
    assert len(provider.revocations) == 2


@pytest.mark.asyncio
async def test_malformed_marker_blocks_approval_and_holds_verdict(monkeypatch):
    malformed = (
        f"{PRReviewHeader.REGULAR.value} \U0001f50d\n\nold review\n\n"
        "<!-- pr-agent-review-state:v1\n{not valid json}\n-->"
    )
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    provider = Provider(previous, "def save():\n    return 2\n", comment_body=malformed)

    reviewer = await _run_case(monkeypatch, provider, risk="low", recommendation="no_concerns_found")

    assert reviewer._review_state_blocked is True
    assert reviewer._review_state_block_reason == "invalid_marker"
    assert reviewer._merge_recommendation_status == "needs_review"
    assert provider.merge_statuses == ["needs_review"]
    assert provider.approvals == []
    assert len(provider.revocations) == 2
    assert "could not be updated" in provider.revocations[-1]
    assert "Review finding state" in provider.comments[0].body


@pytest.mark.asyncio
async def test_oversized_state_marker_blocks_approval_and_holds_verdict(monkeypatch):
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    provider = Provider(previous, "def save():\n    return 2\n")
    provider.max_comment_chars = 200  # neither the new nor the previous state marker fits

    reviewer = await _run_case(monkeypatch, provider, risk="low", recommendation="no_concerns_found")

    assert reviewer._review_state_blocked is True
    assert reviewer._review_state_block_reason == "state_size"
    assert reviewer._review_state_result is None
    assert reviewer._merge_recommendation_status == "needs_review"
    assert provider.merge_statuses == ["needs_review"]
    assert provider.approvals == []
    assert len(provider.revocations) == 2
    assert "could not be updated" in provider.revocations[-1]
    bodies = [body for body, _tmp, _kw in provider.published]
    assert any("held at `needs_review`" in body for body in bodies)


@pytest.mark.asyncio
async def test_contradictory_active_finding_clean_low_refuses_without_collision(monkeypatch):
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    finding_id = previous["findings"][0]["finding_id"]
    content = "def save():\n    lock.acquire()\n    return value\n"
    provider = Provider(previous, content)

    reviewer = await _run_case(
        monkeypatch, provider, risk="low", recommendation="no_concerns_found",
        verified_same_head=False,
    )

    result = reviewer._review_state_result
    assert result is not None
    assert result.incomplete is False
    assert result.state["findings"][0]["finding_id"] == finding_id
    assert result.state["findings"][0]["state"] == "ACTIVE"
    assert reviewer._merge_recommendation_status == "needs_review"
    assert provider.merge_statuses == ["needs_review"]
    assert provider.approvals == []
    assert len(provider.revocations) == 2
    assert "active review findings remain unresolved" in provider.revocations[-1]
    body = provider.comments[0].body
    assert "Review finding state" in body
    assert "active findings remain unresolved" in body
    assert _published_state(provider)["findings"][0]["state"] == "ACTIVE"


@pytest.mark.asyncio
async def test_reported_finding_with_clean_low_recommendation_refuses(monkeypatch):
    previous = reconcile_review_findings(None, [], allow_resolution=False, head_sha=HEAD).state
    content = "def save():\n    lock.acquire()\n    return value\n"
    provider = Provider(previous, content)

    reviewer = await _run_case(
        monkeypatch, provider, risk="low", recommendation="no_concerns_found",
        issues=(issue(20),),
    )

    result = reviewer._review_state_result
    assert result is not None
    assert result.incomplete is False
    assert any(item["state"] == "ACTIVE" for item in result.state["findings"])
    assert reviewer._merge_recommendation_status == "needs_review"
    assert provider.merge_statuses == ["needs_review"]
    assert provider.approvals == []
    assert len(provider.revocations) == 2
    assert "active review findings remain unresolved" in provider.revocations[-1]
    assert _published_state(provider)["findings"][0]["state"] == "ACTIVE"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [200, 702, 707, 712, 722, 742])
async def test_overflow_emits_consistent_non_clean_standalone_warning(monkeypatch, limit):
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    provider = Provider(previous, "def save():\n    return 2\n")

    reviewer = await _run_case(
        monkeypatch, provider, risk="low", recommendation="no_concerns_found", limit=limit,
    )

    assert reviewer._review_state_blocked is True
    assert reviewer._review_state_block_reason == "state_size"
    assert reviewer._review_state_result is None
    assert reviewer._review_state_preserved is False
    assert reviewer._merge_recommendation_status == "needs_review"
    assert provider.merge_statuses == ["needs_review"]
    assert provider.approvals == []
    assert len(provider.revocations) == 2
    assert "could not be updated" in provider.revocations[-1]
    # Earlier authoritative state stays untouched; previous marker remains canonical.
    assert provider.edited == []
    assert parse_review_state(provider.comments[0].body).state == previous
    # Structured output carries the same held verdict and failed state check.
    assert len(provider.structured) == 1
    structured_review = provider.structured[0]["review"]
    assert structured_review["merge_recommendation"] == "needs_review"
    assert any(
        check["name"] == "Review finding state" and check["passed"] is False
        for check in structured_review["merge_recommendation_checks"]
    )
    # The standalone warning comment is complete, non-clean and carries no state marker.
    bodies = [body for body, temporary, _kw in provider.published if not temporary]
    assert len(bodies) == 1
    body = bodies[0]
    assert body.startswith("## Standalone PR Review")
    assert "Merge recommendation: Needs review" in body
    assert "Merge recommendation: No concerns found" not in body
    assert "Review finding state: could not be updated safely" in body
    assert "held at `needs_review`" in body
    assert "No issues found." in body
    assert "pr-agent-review-state" not in body


@pytest.mark.asyncio
async def test_overflow_preserves_previous_marker_when_full_body_can_coexist(monkeypatch):
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    content = "def save():\n    lock.acquire()\n    return value\n"
    provider = Provider(previous, content)
    issues = tuple(issue(20 + index, "lock acquired without release") for index in range(4))

    reviewer = await _run_case(
        monkeypatch, provider, risk="low", recommendation="no_concerns_found",
        issues=issues, limit=2565,
    )

    assert reviewer._review_state_blocked is True
    assert reviewer._review_state_block_reason == "state_size"
    assert reviewer._review_state_result is None
    assert reviewer._review_state_preserved is True
    assert reviewer._merge_recommendation_status == "needs_review"
    assert provider.merge_statuses == ["needs_review"]
    assert provider.approvals == []
    assert len(provider.revocations) == 2
    assert len(provider.edited) == 1
    body = provider.edited[0][1]
    assert parse_review_state(body).state == previous
    assert "Merge recommendation: Needs review" in body
    assert "Merge recommendation: No concerns found" not in body
    assert "Review finding state" in body
    assert "could not be updated safely" in body
    assert "held at `needs_review`" in body
    assert len(provider.structured) == 1
    assert provider.structured[0]["review"]["merge_recommendation"] == "needs_review"
    assert any(
        check["name"] == "Review finding state" and check["passed"] is False
        for check in provider.structured[0]["review"]["merge_recommendation_checks"]
    )


@pytest.mark.asyncio
async def test_clean_resolved_run_holds_when_start_withdrawal_is_unconfirmed(monkeypatch):
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    provider = Provider(previous, "def save():\n    return 2\n")
    calls = []

    def unconfirmed(body=""):
        calls.append(body)
        return False

    reviewer = await _run_case(
        monkeypatch, provider, risk="low", recommendation="no_concerns_found",
        revoke=unconfirmed,
    )

    assert reviewer._review_state_result is not None
    assert reviewer._review_state_result.incomplete is False
    assert reviewer._merge_recommendation_status == "no_concerns_found"
    assert provider.approvals == []
    assert len(calls) == 1  # no blind retry of an unconfirmed withdrawal
    assert reviewer._review_done is True


@pytest.mark.asyncio
async def test_clean_resolved_run_holds_when_start_withdrawal_raises(monkeypatch):
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    provider = Provider(previous, "def save():\n    return 2\n")
    calls = []

    def raising(body=""):
        calls.append(body)
        raise RuntimeError("revoke down")

    reviewer = await _run_case(
        monkeypatch, provider, risk="low", recommendation="no_concerns_found",
        revoke=raising,
    )

    assert reviewer._review_state_result is not None
    assert reviewer._review_state_result.incomplete is False
    assert provider.approvals == []
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_clean_resolved_run_holds_when_start_withdrawal_readback_is_uncertain(monkeypatch):
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    provider = Provider(previous, "def save():\n    return 2\n")
    calls = []

    def uncertain(body=""):
        calls.append(body)

    await _run_case(
        monkeypatch, provider, risk="low", recommendation="no_concerns_found",
        revoke=uncertain,
    )

    assert provider.approvals == []
    assert len(calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["false", "raise"])
async def test_failed_refusal_withdrawal_still_never_approves(monkeypatch, failure):
    previous = reconcile_review_findings(None, [finding(2)], allow_resolution=False, head_sha=HEAD).state
    provider = Provider(previous, "def save():\n    lock.acquire()\n    return value\n")
    calls = []

    def revoke(body=""):
        calls.append(body)
        if len(calls) == 1:
            return True
        if failure == "raise":
            raise RuntimeError("refusal revoke down")
        return False

    reviewer = await _run_case(
        monkeypatch, provider, risk="low", recommendation="no_concerns_found",
        revoke=revoke,
    )

    assert reviewer._review_state_result is not None
    assert reviewer._review_state_result.incomplete is True
    assert provider.approvals == []
    assert len(calls) == 2
