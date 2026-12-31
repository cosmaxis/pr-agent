"""CX-35 host-only approval allowlist tests (PR-Agent 0.52.0-cosmaxis.1).

Covers the three spec groups:
1. Trusted author logins / emails only affect ``are_all_authors_human``.
2. Approvable sensitive paths remove only the sensitive-path veto.
3. Repository ``.pr_agent.toml`` and comment args cannot set any of the allowlists.
"""

import copy
from types import SimpleNamespace

import pytest

from pr_agent.algo import deterministic_risk as dr
from pr_agent.algo import merge_verdict as mv
from pr_agent.algo.cli_args import CliArgs
from pr_agent.algo.host_policy import (
    approvable_sensitive_patterns,
    is_trusted_author_email,
    is_trusted_author_login,
    trusted_author_emails,
    trusted_author_logins,
)
from pr_agent.algo.output_models import PRReview
from pr_agent.algo.types import EDIT_TYPE, FilePatchInfo
from pr_agent.config_loader import get_settings
from pr_agent.config_security import (
    CLI_HOST_ONLY_KEYS_BY_SECTION,
    PER_DIRECTORY_HOST_ONLY_KEYS_BY_SECTION,
    REPO_HOST_ONLY_KEYS_BY_SECTION,
    is_repo_host_only_key,
)
from pr_agent.git_providers.github_provider import GithubProvider
from tests.unittest._settings_helpers import restore_settings, snapshot_settings

ALLOWLIST_KEYS = (
    "pr_reviewer.trusted_author_logins",
    "pr_reviewer.trusted_author_emails",
    "pr_reviewer.approvable_sensitive_paths",
    # Tests may narrow sensitive_paths to exercise glob ordering; restore it with the allowlists.
    "pr_reviewer.sensitive_paths",
)


@pytest.fixture
def allowlists():
    snapshot = snapshot_settings(ALLOWLIST_KEYS)
    settings = get_settings()
    settings.set("pr_reviewer.trusted_author_logins", "")
    settings.set("pr_reviewer.trusted_author_emails", "")
    settings.set("pr_reviewer.approvable_sensitive_paths", "")
    yield settings
    restore_settings(snapshot)


def _provider(pr):
    provider = GithubProvider.__new__(GithubProvider)
    provider.pr = pr
    return provider


def _pr(author_type="User", author_login="octocat", commits=None):
    pr = SimpleNamespace(
        head=SimpleNamespace(sha="head123"),
        user=SimpleNamespace(type=author_type, login=author_login),
    )
    pr.get_commits = lambda: commits or []
    return pr


def _commit(author_type=None, author_login=None, email="dev@example.com", name="Dev"):
    author = None if author_type is None else SimpleNamespace(type=author_type, login=author_login)
    return SimpleNamespace(
        author=author,
        commit=SimpleNamespace(author=SimpleNamespace(name=name, email=email)),
    )


# ---------------------------------------------------------------------------
# Group 1: trusted author logins / emails
# ---------------------------------------------------------------------------


def test_empty_allowlists_keep_default_fail_closed_behaviour(allowlists):
    assert trusted_author_logins() == frozenset()
    assert trusted_author_emails() == ()
    assert approvable_sensitive_patterns() == frozenset()
    assert is_trusted_author_login("openbotgit[bot]") is False
    assert is_trusted_author_email("agent@openbot.local") is False

    pr = _pr(commits=[_commit(author_type="Bot", author_login="openbotgit[bot]")])
    assert _provider(pr).are_all_authors_human() is False

    unlinked = _pr(commits=[_commit(author_type=None, email="agent@openbot.local")])
    assert _provider(unlinked).are_all_authors_human() is False


def test_allowlisted_bot_login_passes(allowlists):
    allowlists.set("pr_reviewer.trusted_author_logins", "openbotgit[bot]")
    pr = _pr(commits=[_commit(author_type="Bot", author_login="openbotgit[bot]")])
    assert _provider(pr).are_all_authors_human() is True


def test_allowlisted_bot_login_is_case_insensitive_and_trimmed(allowlists):
    allowlists.set("pr_reviewer.trusted_author_logins", " OpenBotGit[BOT] , other[bot]")
    pr = _pr(commits=[_commit(author_type="Bot", author_login="openbotgit[bot]")])
    assert _provider(pr).are_all_authors_human() is True


def test_unknown_bot_login_still_fails(allowlists):
    allowlists.set("pr_reviewer.trusted_author_logins", "openbotgit[bot]")
    pr = _pr(commits=[_commit(author_type="Bot", author_login="dependabot[bot]")])
    assert _provider(pr).are_all_authors_human() is False


def test_allowlisted_email_domain_passes_for_unlinked_author(allowlists):
    allowlists.set("pr_reviewer.trusted_author_emails", "@openbot.local")
    pr = _pr(commits=[_commit(author_type=None, email="agent-e8bd@openbot.local")])
    assert _provider(pr).are_all_authors_human() is True


def test_allowlisted_email_exact_address_passes(allowlists):
    allowlists.set("pr_reviewer.trusted_author_emails", "agent@openbot.local")
    pr = _pr(commits=[_commit(author_type=None, email="Agent@OpenBot.local")])
    assert _provider(pr).are_all_authors_human() is True
    other = _pr(commits=[_commit(author_type=None, email="someone-else@openbot.local")])
    assert _provider(other).are_all_authors_human() is False


def test_email_domain_match_is_exact_not_suffix(allowlists):
    allowlists.set("pr_reviewer.trusted_author_emails", "@openbot.local")
    pr = _pr(commits=[_commit(author_type=None, email="agent@evil-openbot.local")])
    assert _provider(pr).are_all_authors_human() is False
    sub = _pr(commits=[_commit(author_type=None, email="agent@sub.openbot.local")])
    assert _provider(sub).are_all_authors_human() is False


def test_unlinked_non_allowlisted_email_fails(allowlists):
    allowlists.set("pr_reviewer.trusted_author_emails", "@openbot.local")
    pr = _pr(commits=[_commit(author_type=None, email="unknown@nowhere.local")])
    assert _provider(pr).are_all_authors_human() is False


def test_bot_pr_author_always_fails_even_if_allowlisted(allowlists):
    allowlists.set("pr_reviewer.trusted_author_logins", "openbotgit[bot]")
    pr = _pr(
        author_type="Bot",
        author_login="openbotgit[bot]",
        commits=[_commit(author_type="Bot", author_login="openbotgit[bot]")],
    )
    assert _provider(pr).are_all_authors_human() is False


def test_allowlisted_bot_login_ignores_bot_noreply_email(allowlists):
    allowlists.set("pr_reviewer.trusted_author_logins", "openbotgit[bot]")
    pr = _pr(
        commits=[
            _commit(
                author_type="Bot",
                author_login="openbotgit[bot]",
                email="12345+openbotgit[bot]@users.noreply.github.com",
                name="openbotgit[bot]",
            )
        ]
    )
    assert _provider(pr).are_all_authors_human() is True


def test_human_commits_still_pass_and_bot_noreply_still_fails(allowlists):
    allowlists.set("pr_reviewer.trusted_author_logins", "openbotgit[bot]")
    human = _pr(commits=[_commit(author_type="User", author_login="octocat")])
    assert _provider(human).are_all_authors_human() is True
    fake = _pr(
        commits=[
            _commit(author_type="User", author_login="octocat", email="29139614+renovate[bot]@users.noreply.github.com")
        ]
    )
    assert _provider(fake).are_all_authors_human() is False


# ---------------------------------------------------------------------------
# Group 2: approvable sensitive paths
# ---------------------------------------------------------------------------


def _file(filename, patch="", edit_type=EDIT_TYPE.MODIFIED, additions=5):
    return FilePatchInfo(
        base_file="",
        head_file="",
        patch=patch,
        filename=filename,
        edit_type=edit_type,
        num_plus_lines=additions,
        num_minus_lines=0,
    )


def _clean_provider():
    return SimpleNamespace(
        get_head_ci_status=lambda: "passed",
        is_head_stale_against_base=lambda: False,
        are_all_authors_human=lambda: True,
    )


def _verdict(diff_files, risk_checks=None, model_recommendation="no_concerns_found", model_risk_level="low"):
    return mv.compute_merge_verdict(
        _clean_provider(),
        diff_files,
        model_recommendation=model_recommendation,
        model_risk_level=model_risk_level,
        risk_checks=mv._UNSET if risk_checks is None else risk_checks,
        max_changed_lines=12000,
    )


def test_sensitive_path_allowlisted_passes_only_when_other_checks_pass(allowlists):
    allowlists.set("pr_reviewer.approvable_sensitive_paths", ".github/workflows/**")
    diff = [_file(".github/workflows/ci.yml")]
    risk = dr.build_risk_checks(diff, include_clean=True)
    assert risk["has_findings"] is False
    assert risk["approved_sensitive_paths"] == [{"file": ".github/workflows/ci.yml", "pattern": ".github/workflows/**"}]
    # finding still present for display
    assert risk["sensitive_paths"] == [
        {"file": ".github/workflows/ci.yml", "pattern": ".github/workflows/**", "approved": True}
    ]

    verdict = _verdict(diff)
    assert verdict["recommendation"] == "no_concerns_found"
    risk_check = next(c for c in verdict["checks"] if c["name"] == "No sensitive paths or risky changes")
    assert risk_check["passed"] is True
    assert "approved sensitive path (host policy)" in risk_check["detail"]
    assert ".github/workflows/ci.yml" in risk_check["detail"]

    # Still fails when another check fails.
    failing = mv.compute_merge_verdict(
        SimpleNamespace(
            get_head_ci_status=lambda: "pending",
            is_head_stale_against_base=lambda: False,
            are_all_authors_human=lambda: True,
        ),
        diff,
        model_recommendation="no_concerns_found",
        model_risk_level="low",
        max_changed_lines=12000,
    )
    assert failing["recommendation"] == "needs_review"
    assert "CI on reviewed head" in failing["decided_by"]


def test_sensitive_path_findings_stay_visible_in_summary(allowlists):
    allowlists.set("pr_reviewer.approvable_sensitive_paths", ".github/workflows/**")
    risk = dr.build_risk_checks([_file(".github/workflows/ci.yml")], include_clean=True)
    row = dr.render_risk_checks(risk, gfm_supported=True)
    assert ".github/workflows/ci.yml" in row
    assert "approved sensitive path" in row
    plain = dr.render_risk_checks(risk, gfm_supported=False)
    assert ".github/workflows/ci.yml" in plain
    assert "approved sensitive path" in plain


def test_non_allowlisted_sensitive_path_still_fails(allowlists):
    allowlists.set("pr_reviewer.approvable_sensitive_paths", ".github/workflows/**")
    diff = [_file("deployments/docker/docker-compose.yml")]
    risk = dr.build_risk_checks(diff, include_clean=True)
    assert risk["has_findings"] is True
    assert risk["approved_sensitive_paths"] == []
    verdict = _verdict(diff)
    assert verdict["recommendation"] == "needs_review"
    assert "No sensitive paths or risky changes" in verdict["decided_by"]


def test_empty_allowlist_keeps_sensitive_path_veto(allowlists):
    diff = [_file(".github/workflows/ci.yml")]
    risk = dr.build_risk_checks(diff, include_clean=True)
    assert risk["has_findings"] is True
    assert risk["approved_sensitive_paths"] == []
    verdict = _verdict(diff)
    assert verdict["recommendation"] == "needs_review"


def test_risky_shape_with_allowlisted_path_still_fails(allowlists):
    allowlists.set("pr_reviewer.approvable_sensitive_paths", ".github/workflows/**")
    # Risky shape: removed Python function in an allowlisted workflow file.
    diff = [_file(".github/workflows/ci.yml", patch="@@ -1,3 +1,2 @@\n-def deploy(env):\n+pass\n")]
    risk = dr.build_risk_checks(diff, include_clean=True)
    assert risk["risky_shapes"], "expected a risky shape to be detected in the fixture"
    assert risk["has_findings"] is True
    verdict = _verdict(diff)
    assert verdict["recommendation"] == "needs_review"
    assert "No sensitive paths or risky changes" in verdict["decided_by"]


def test_deleted_file_with_allowlisted_path_still_fails(allowlists):
    allowlists.set("pr_reviewer.approvable_sensitive_paths", ".github/workflows/**")
    diff = [_file(".github/workflows/ci.yml", edit_type=EDIT_TYPE.DELETED)]
    risk = dr.build_risk_checks(diff, include_clean=True)
    assert risk["deleted_files"] == [".github/workflows/ci.yml"]
    assert risk["has_findings"] is True
    verdict = _verdict(diff)
    assert verdict["recommendation"] == "needs_review"


def test_mixed_approved_and_nonapproved_paths_still_fails(allowlists):
    allowlists.set("pr_reviewer.approvable_sensitive_paths", ".github/workflows/**")
    diff = [_file(".github/workflows/ci.yml"), _file("package.json")]
    risk = dr.build_risk_checks(diff, include_clean=True)
    assert risk["has_findings"] is True
    assert len(risk["approved_sensitive_paths"]) == 1
    verdict = _verdict(diff)
    assert verdict["recommendation"] == "needs_review"
    risk_check = next(c for c in verdict["checks"] if c["name"] == "No sensitive paths or risky changes")
    assert risk_check["passed"] is False
    assert "1 finding(s)" in risk_check["detail"]
    assert "approved sensitive path (host policy)" in risk_check["detail"]


def test_approvable_patterns_is_comma_list_setting(allowlists):
    allowlists.set("pr_reviewer.approvable_sensitive_paths", ".github/workflows/**, docker-compose*.yml")
    assert approvable_sensitive_patterns() == frozenset({".github/workflows/**", "docker-compose*.yml"})


def test_changed_lines_cap_and_model_veto_still_apply(allowlists):
    allowlists.set("pr_reviewer.approvable_sensitive_paths", ".github/workflows/**")
    diff = [_file(".github/workflows/ci.yml", additions=500)]
    capped = mv.compute_merge_verdict(
        _clean_provider(), diff, model_recommendation="no_concerns_found", model_risk_level="low", max_changed_lines=100
    )
    assert capped["recommendation"] == "needs_review"
    assert "Changed lines within cap" in capped["decided_by"]

    model_veto = _verdict(diff, model_recommendation="changes_required")
    assert model_veto["recommendation"] == "changes_required"


# ---------------------------------------------------------------------------
# Group 3: host-only enforcement
# ---------------------------------------------------------------------------


def test_keys_are_host_only_in_every_filter():
    for key in ("trusted_author_logins", "trusted_author_emails", "approvable_sensitive_paths"):
        assert is_repo_host_only_key("pr_reviewer", key) is True
        assert key in REPO_HOST_ONLY_KEYS_BY_SECTION["pr_reviewer"]
        assert key in CLI_HOST_ONLY_KEYS_BY_SECTION["pr_reviewer"]
        assert key in PER_DIRECTORY_HOST_ONLY_KEYS_BY_SECTION["pr_reviewer"]


@pytest.mark.parametrize(
    "arg",
    [
        "--pr_reviewer.trusted_author_logins=openbotgit[bot]",
        "--pr_reviewer.trusted_author_emails=@openbot.local",
        "--pr_reviewer.approvable_sensitive_paths=.github/workflows/**",
        "--pr_reviewer__trusted_author_logins=openbotgit[bot]",
        "--pr_reviewer__approvable_sensitive_paths=docker-compose*.yml",
        "--pr_reviewer={trusted_author_logins: [openbotgit[bot]]}",
        "--pr_reviewer.trusted_author_logins=*",
    ],
)
def test_comment_args_cannot_set_allowlists(arg):
    ok, offending = CliArgs.validate_user_args([arg])
    assert ok is False
    assert offending


def test_repo_settings_cannot_set_allowlists(monkeypatch):
    from tests.unittest.test_apply_repo_settings_security import FakeGitProvider, _install_provider

    snapshot = snapshot_settings((*ALLOWLIST_KEYS, "config.use_repo_settings_file"))
    try:
        settings = get_settings()
        settings.set("pr_reviewer.trusted_author_logins", "host-admin[bot]")
        settings.set("pr_reviewer.trusted_author_emails", "@host.local")
        settings.set("pr_reviewer.approvable_sensitive_paths", "host-only/**")
        settings.set("config.use_repo_settings_file", True)

        repo_toml = (
            b"[pr_reviewer]\n"
            b'trusted_author_logins = "openbotgit[bot]"\n'
            b'trusted_author_emails = "@openbot.local"\n'
            b'approvable_sensitive_paths = ".github/workflows/**"\n'
            b"num_max_findings = 11\n"
        )
        provider = FakeGitProvider(repo_settings_bytes=repo_toml)
        _install_provider(monkeypatch, provider)

        from pr_agent.git_providers.utils import apply_repo_settings

        apply_repo_settings("https://example.com/owner/repo/pull/1")

        pr_reviewer = copy.deepcopy(dict(settings.pr_reviewer))
        assert pr_reviewer["trusted_author_logins"] == "host-admin[bot]"
        assert pr_reviewer["trusted_author_emails"] == "@host.local"
        assert pr_reviewer["approvable_sensitive_paths"] == "host-only/**"
        # A normal repo-configurable key still applies, so the file was loaded and only these keys were dropped.
        assert pr_reviewer["num_max_findings"] == 11
    finally:
        restore_settings(snapshot)


# ---------------------------------------------------------------------------
# Schema tolerance for boolean relevant_tests / security_concerns
# ---------------------------------------------------------------------------


def test_review_schema_tolerates_boolean_relevant_tests_and_security_concerns():
    parsed = PRReview.model_validate(
        {
            "review": {
                "relevant_tests": True,
                "security_concerns": False,
                "key_issues_to_review": [],
            }
        }
    )
    assert parsed.review.relevant_tests == "Yes"
    assert parsed.review.security_concerns == "No"

    parsed_false = PRReview.model_validate(
        {"review": {"relevant_tests": False, "security_concerns": True, "key_issues_to_review": []}}
    )
    assert parsed_false.review.relevant_tests == "No"
    assert parsed_false.review.security_concerns


def test_review_schema_still_rejects_invalid_literals():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PRReview.model_validate({"review": {"relevant_tests": "maybe", "key_issues_to_review": []}})


# ---------------------------------------------------------------------------
# Review follow-ups (cosmaxis-reviewer on PR #1)
# ---------------------------------------------------------------------------


def test_approved_decision_is_by_path_not_winning_glob(allowlists):
    """An allowlisted glob shadowed by an earlier non-allowlisted glob still approves the path."""
    allowlists.set("pr_reviewer.sensitive_paths", ["package.json", ".github/workflows/**"])
    allowlists.set("pr_reviewer.approvable_sensitive_paths", ".github/workflows/**")
    risk = dr.build_risk_checks([_file(".github/workflows/ci.yml")], include_clean=True)
    assert risk["approved_sensitive_paths"] == [{"file": ".github/workflows/ci.yml", "pattern": ".github/workflows/**"}]
    assert risk["has_findings"] is False

    # A path matching an allowlisted glob and a non-allowlisted one is approved, not vetoed by order.
    allowlists.set("pr_reviewer.sensitive_paths", [".github/**", ".github/workflows/**"])
    allowlists.set("pr_reviewer.approvable_sensitive_paths", ".github/workflows/**")
    risk2 = dr.build_risk_checks([_file(".github/workflows/ci.yml")], include_clean=True)
    assert risk2["has_findings"] is False
    assert risk2["approved_sensitive_paths"][0]["file"] == ".github/workflows/ci.yml"


def test_unlinked_allowlisted_email_with_bot_name_still_fails(allowlists):
    allowlists.set("pr_reviewer.trusted_author_emails", "@openbot.local")
    pr = _pr(commits=[_commit(author_type=None, email="agent@openbot.local", name="dependabot[bot]")])
    assert _provider(pr).are_all_authors_human() is False
    ok = _pr(commits=[_commit(author_type=None, email="agent@openbot.local", name="OpenBot Devin")])
    assert _provider(ok).are_all_authors_human() is True


def test_verdict_counts_blocking_findings_not_hand_built_approved_list(allowlists):
    risk = {
        "has_findings": True,
        "sensitive_paths": [
            {"file": "a.yml", "pattern": "x", "approved": True},
            {"file": "b.json", "pattern": "package.json", "approved": False},
        ],
        "approved_sensitive_paths": [{"file": "a.yml", "pattern": "x"}],
        "risky_shapes": [],
        "deleted_files": [],
    }
    verdict = _verdict([_file("b.json")], risk_checks=risk)
    check = next(c for c in verdict["checks"] if c["name"] == "No sensitive paths or risky changes")
    assert check["passed"] is False
    assert check["detail"].startswith("1 finding(s)")
    assert "approved sensitive path (host policy)" in check["detail"]
