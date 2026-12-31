"""Host-only allowlists that let PR-Agent approve specific non-human or sensitive-path cases.

These settings come from the PR-Agent host environment only (``PR_REVIEWER__TRUSTED_AUTHOR_LOGINS``,
``PR_REVIEWER__TRUSTED_AUTHOR_EMAILS`` and ``PR_REVIEWER__APPROVABLE_SENSITIVE_PATHS``). They are listed
as host-only in ``pr_agent.config_security`` so repository ``.pr_agent.toml`` files and comment arguments
cannot set them. An empty or missing allowlist keeps the default fail-closed behaviour.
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


def _setting(name: str) -> Any:
    try:
        return get_settings().pr_reviewer.get(name, "")
    except Exception:
        return ""


def trusted_author_logins() -> frozenset[str]:
    """Return allowlisted GitHub logins (lower-cased) that may author commits in a PR."""
    return frozenset(entry.lower() for entry in _as_entries(_setting("trusted_author_logins")))


def trusted_author_emails() -> tuple[str, ...]:
    """Return allowlisted git author emails (lower-cased). ``@domain`` entries match that exact domain."""
    return tuple(entry.lower() for entry in _as_entries(_setting("trusted_author_emails")))


def is_trusted_author_login(login: str | None) -> bool:
    if not isinstance(login, str) or not login.strip():
        return False
    return login.strip().lower() in trusted_author_logins()


def is_trusted_author_email(email: str | None) -> bool:
    if not isinstance(email, str) or not email.strip():
        return False
    candidate = email.strip().lower()
    if "@" not in candidate:
        return False
    domain = candidate.rsplit("@", 1)[1]
    for entry in trusted_author_emails():
        if entry.startswith("@"):
            if domain == entry[1:]:
                return True
        elif candidate == entry:
            return True
    return False


def approvable_sensitive_patterns() -> frozenset[str]:
    """Return allowlisted sensitive-path globs whose hit does not by itself veto a clean verdict."""
    return frozenset(_as_entries(_setting("approvable_sensitive_paths")))


def is_approved_sensitive_pattern(pattern: str | None) -> bool:
    if not isinstance(pattern, str) or not pattern.strip():
        return False
    return pattern.strip() in approvable_sensitive_patterns()


def is_approved_sensitive_match(item: Any) -> bool:
    """Whether one sensitive-path match entry is covered by the host allowlist."""
    if not isinstance(item, dict):
        return False
    if item.get("approved") is True:
        return True
    return is_approved_sensitive_pattern(item.get("pattern"))
