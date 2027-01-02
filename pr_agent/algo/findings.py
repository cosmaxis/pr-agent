"""Shared internal representation for review findings."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pr_agent.algo.utils import _as_line

_SUGGESTION_FENCE_RE = re.compile(r"```[ \t]*suggestion\b", re.IGNORECASE)


@dataclass(frozen=True)
class Finding:
    path: str
    body: str
    line_start: int | None = None
    line_end: int | None = None
    header: str | None = None
    label: str | None = None
    existing_code: str | None = None
    improved_code: str | None = None
    score: int | float | str | None = None
    confidence: int | None = None
    reply: str | None = None
    anchor_symbol: str | None = None
    anchor_rule: str | None = None
    anchor_cause: str | None = None
    severity: str | None = None
    impact_class: str | None = None
    impact_expected: str | None = None
    impact_trigger: str | None = None
    impact_observed: str | None = None
    impact_check: str | None = None
    question: str | None = None

    @property
    def rendered_body(self) -> str:
        if self.header:
            return f"**{self.header}**\n\n{self.body}"
        return self.body

    @classmethod
    def from_review_issue(cls, issue: object) -> Finding | None:
        if not isinstance(issue, Mapping):
            return None
        path = str(issue.get("relevant_file") or issue.get("path") or "").strip()
        body = _SUGGESTION_FENCE_RE.sub(
            "```text", str(issue.get("issue_content") or issue.get("body") or "").strip()
        )
        header = str(issue.get("issue_header") or "").strip()
        if header.lower() == "possible bug":
            header = "Possible Issue"
        if not path or not body:
            return None

        start = _as_line(issue.get("start_line"))
        end = (_as_line(issue.get("end_line")) or start) if start is not None else None
        confidence = issue.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, int):
            confidence = None
        severity = issue.get("severity")
        existing_code = issue.get("existing_code")
        improved_code = issue.get("improved_code")

        def _text(key: str) -> str | None:
            value = issue.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            return None

        return cls(
            path=path,
            body=body,
            line_start=start,
            line_end=end,
            header=header or None,
            existing_code=existing_code if isinstance(existing_code, str) else None,
            improved_code=improved_code if isinstance(improved_code, str) else None,
            confidence=confidence,
            anchor_symbol=_text("anchor_symbol"),
            anchor_rule=_text("anchor_rule"),
            anchor_cause=_text("anchor_cause"),
            severity=severity if isinstance(severity, str) and severity.strip() else None,
            impact_class=_text("impact_class"),
            impact_expected=_text("impact_expected"),
            impact_trigger=_text("impact_trigger"),
            impact_observed=_text("impact_observed"),
            impact_check=_text("impact_check"),
            question=_text("question"),
        )


    def to_inline_comment(
        self,
        body: str,
        *,
        fallback_to_pr_comment: bool | None = None,
        original_suggestion: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        comment = {
            "body": body,
            "relevant_file": self.path,
            "relevant_lines_start": self.line_start,
            "relevant_lines_end": self.line_end,
        }
        if fallback_to_pr_comment is not None:
            comment["fallback_to_pr_comment"] = fallback_to_pr_comment
        if original_suggestion is not None:
            comment["original_suggestion"] = original_suggestion
        return comment
