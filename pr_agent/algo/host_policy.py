"""Host-only allowlists that let PR-Agent approve specific non-human or sensitive-path cases.

These settings come from the PR-Agent host environment only (``PR_REVIEWER__TRUSTED_AUTHOR_LOGINS``,
``PR_REVIEWER__TRUSTED_AUTHOR_EMAILS`` and ``PR_REVIEWER__APPROVABLE_SENSITIVE_PATHS``). They are listed
as host-only in ``pr_agent.config_security`` so repository ``.pr_agent.toml`` files and comment arguments
cannot set them. An empty or missing allowlist keeps the default fail-closed behaviour.

``TRUSTED_AUTHOR_LOGINS`` holds exact GitHub bot logins (a trusted bot may open a PR or author a commit).
``TRUSTED_AUTHOR_EMAILS`` holds exact commit-author emails for unlinked commits; there is no ``@domain``
wildcard. The reviewer app's own login is never trusted (self-approval is blocked).
"""

from __future__ import annotations

from typing import Any

from pr_agent.config_loader import get_settings


def _as_entries(value: Any) -> list[str]:
    """Normalise a comma-separated string or list setting into stripped non-empty entries."""
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, str):
        parts = value.split(",")
    elif isinstance(value, (list, tuple, set, frozenset)):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.extend(item.split(","))
    else:
        return []
    return [part.strip() for part in parts if isinstance(part, str) and part.strip()]


def trusted_author_logins() -> frozenset[str]:
    """Return allowlisted GitHub bot logins (lower-cased, exact, ``[bot]`` logins only).

    Domain-like or wildcard entries are ignored: the owner decision allows only exact
    GitHub bot logins, never a pattern.
    """
    try:
        value = get_settings().pr_reviewer.get("trusted_author_logins", "")
    except Exception:
        return frozenset()
    return frozenset(
        entry.lower() for entry in _as_entries(value)
        if entry.lower().endswith("[bot]") and "*" not in entry and "?" not in entry
    )


def trusted_author_emails() -> tuple[str, ...]:
    """Return allowlisted exact git author emails (lower-cased).

    Only exact addresses count. A domain entry such as ``@openbot.local`` is not a
    wildcard and never matches anything; the owner decision allows no domain trust.
    """
    try:
        value = get_settings().pr_reviewer.get("trusted_author_emails", "")
    except Exception:
        return ()
    return tuple(
        entry.lower() for entry in _as_entries(value)
        if not entry.startswith("@") and "@" in entry and "*" not in entry and "?" not in entry
    )


def is_trusted_author_login(login: str | None) -> bool:
    """Whether this exact GitHub bot login is on the host allowlist."""
    if not isinstance(login, str) or not login.strip():
        return False
    candidate = login.strip().lower()
    if "[bot]" not in candidate:
        return False
    return candidate in trusted_author_logins()


def is_trusted_author_email(email: str | None) -> bool:
    """Whether this exact commit-author email is on the host allowlist (no domain matching)."""
    if not isinstance(email, str) or not email.strip():
        return False
    candidate = email.strip().lower()
    if "@" not in candidate:
        return False
    return candidate in trusted_author_emails()


def presents_as_bot(name: str | None, email: str | None) -> bool:
    """Whether a commit author presents itself as a bot by name or noreply address."""
    n = (name or "").strip().lower()
    e = (email or "").strip().lower()
    return "[bot]" in n or "[bot]" in e or e.endswith("@users.noreply.github.com")


def approvable_sensitive_patterns() -> frozenset[str]:
    """Return allowlisted sensitive-path globs whose hit does not by itself veto a clean verdict."""
    try:
        value = get_settings().pr_reviewer.get("approvable_sensitive_paths", "")
    except Exception:
        return frozenset()
    return frozenset(_as_entries(value))


def is_approved_sensitive_pattern(pattern: str | None) -> bool:
    if not isinstance(pattern, str) or not pattern.strip():
        return False
    return pattern.strip() in approvable_sensitive_patterns()
