"""Persist review finding state across runs."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pr_agent.algo.finding_severity import (
    EVIDENCE_RECORD_FIELDS,
    SEVERITIES,
    assess_finding,
    compare_severity,
)
from pr_agent.algo.findings import Finding
from pr_agent.algo.i18n import t
from pr_agent.algo.inline_comment_dedup import key_issue_fingerprint
from pr_agent.algo.markdown_span import _markdown_code_span
from pr_agent.algo.utils import _as_line

STATE_SCHEMA_VERSION = 1
DEFAULT_MAX_RESOLVED_FINDINGS = 20
_STATE_MARKER_RE = re.compile(
    r"<!-- pr-agent-review-state:v(?P<version>\d+)\n(?P<payload>.*?)\n-->",
    re.DOTALL,
)
_STATE_MARKER_NAMESPACE = "<!-- pr-agent-review-state"
_WHITESPACE_RE = re.compile(r"\s+")
_VALID_STATES = {"ACTIVE", "RESOLVED"}
_FINDING_HEADER_RE = re.compile(r"\*\*(?P<header>[^*\n]+)\*\*\n\n(?P<content>.*)", re.DOTALL)
# The reviewer stores this header in English so a finding id does not depend on the response language.
_STORED_POSSIBLE_ISSUE_HEADER = "**Possible Issue**\n\n"


@dataclass(frozen=True)
class ParsedReviewState:
    state: dict[str, Any] | None
    present: bool
    valid: bool


@dataclass(frozen=True)
class ReconciliationResult:
    state: dict[str, Any]
    changed: bool
    resolved_ids: tuple[str, ...]
    reopened_ids: tuple[str, ...]
    ambiguous_ids: tuple[str, ...] = ()
    migrated_ids: tuple[str, ...] = ()
    # Findings left ACTIVE because same-head verification had no positive evidence.
    unverified_ids: tuple[str, ...] = ()
    incomplete: bool = False
    # Severity evolution across runs: legacy records that gained a severity, valid upgrades,
    # refused severity claims (unchanged/downgraded evidence) and invalid claims. Conflicts
    # and invalid claims hold the run for adjudication.
    severity_migrated_ids: tuple[str, ...] = ()
    severity_upgraded_ids: tuple[str, ...] = ()
    severity_conflict_ids: tuple[str, ...] = ()
    severity_invalid_ids: tuple[str, ...] = ()


def _timestamp(value: str | None) -> str:
    if value:
        return value
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


ANCHOR_FIELDS = ("anchor_symbol", "anchor_rule", "anchor_cause")
# Evidence labels same_head_absence_evidence can return; only these count for verified same-head
# resolution, so a caller-supplied mapping with an unrelated string cannot resolve a finding.
SAME_HEAD_ABSENCE_EVIDENCE_CODES = frozenset({
    "quoted-code-absent",
    "anchor-symbol-absent",
    "anchor-range-missing",
})
MAX_ANCHOR_SYMBOL_CHARS = 200
MAX_EXISTING_CODE_CHARS = 4000
MAX_SEVERITY_OBSERVATIONS = 10
MAX_OBSERVATION_TEXT_CHARS = 120
# Per-finding record keys that carry the severity claim and its impact evidence.
_SEVERITY_RECORD_KEYS = ("severity", "impact_class", *EVIDENCE_RECORD_FIELDS)
_OBSERVATION_DISPOSITIONS = frozenset({"migrated", "upgrade", "conflict"})


def _normalize_anchor_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return _WHITESPACE_RE.sub(" ", value).strip().lower()


def _legacy_fingerprint(path: str, body: str) -> str:
    # Prose identity kept from the first schema: it ignores whitespace and case so a re-wrapped
    # or re-capitalised finding keeps its legacy id, and old state markers stay readable.
    return key_issue_fingerprint(path, _WHITESPACE_RE.sub(" ", body).lower())


def _anchor_values(finding: Finding | Mapping[str, Any]) -> dict[str, str]:
    values = {}
    for key in ANCHOR_FIELDS:
        raw = getattr(finding, key, None) if isinstance(finding, Finding) else finding.get(key)
        text = _normalize_anchor_text(raw)
        if text:
            values[key] = text
    return values


def _anchor_fingerprint(path: str, anchors: Mapping[str, str]) -> str | None:
    if not anchors:
        return None
    key = "anchor|{}|{}|{}|{}".format(
        path,
        anchors.get("anchor_symbol", ""),
        anchors.get("anchor_rule", ""),
        anchors.get("anchor_cause", ""),
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _finding_claim_fields(finding: Finding | Mapping[str, Any]) -> dict[str, str]:
    """Return the raw severity/evidence claim values a finding carries, as written."""
    claims = {}
    for key in _SEVERITY_RECORD_KEYS:
        raw = getattr(finding, key, None) if isinstance(finding, Finding) else finding.get(key)
        if isinstance(raw, str) and raw.strip():
            claims[key] = raw.strip()
    return claims


def _severity_record_fields(record: Mapping[str, Any],
                            claims: Mapping[str, str]) -> dict[str, Any]:
    """Return the validated severity fields to store for a finding (empty when invalid).

    The claim is validated against the normalized record (cleaned path, anchors, lines) so
    the stored evidence fingerprint matches what state validation recomputes later.
    """
    source = {**record, **claims}
    assessment = assess_finding(source)
    if not assessment.valid:
        return {}
    fields: dict[str, Any] = {
        "severity": assessment.severity,
        "impact_class": assessment.impact_class,
        "severity_evidence_hash": assessment.evidence_hash,
    }
    for key in EVIDENCE_RECORD_FIELDS:
        value = source.get(key)
        if isinstance(value, str) and value.strip():
            fields[key] = value.strip()
    return fields


def normalize_finding(finding: Finding | Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the stable, display-oriented fields needed for reconciliation.

    ``finding_id`` is derived from the location plus the symbol/rule/cause anchor when the
    finding carries one, and falls back to the legacy prose fingerprint otherwise. The prose
    fingerprint is always kept as ``legacy_finding_id`` so state written before anchors existed
    stays readable and matchable.
    """
    if isinstance(finding, Finding):
        path = finding.path
        body = finding.rendered_body.strip()
        start = finding.line_start
        end = finding.line_end
        existing_code = finding.existing_code
    elif isinstance(finding, Mapping):
        path = str(finding.get("path") or "").strip()
        body = str(finding.get("body") or "").strip()
        start = _as_line(finding.get("line_start"))
        end = _as_line(finding.get("line_end"))
        existing_code = finding.get("existing_code")
    else:
        return None
    path = path.strip().strip(chr(96)).lstrip("/")
    if not path or not body:
        return None

    # The fingerprint ignores whitespace so re-wrapped prose stays the same finding, but the
    # body is what the resolved section renders, so it keeps the line breaks the reviewer used.
    legacy_id = _legacy_fingerprint(path, body)
    anchors = _anchor_values(finding)
    anchor_id = _anchor_fingerprint(path, anchors)
    if start is not None and end is None:
        end = start
    if start is not None and end is not None and end < start:
        end = start

    normalized = {
        "finding_id": anchor_id or legacy_id,
        "state": "ACTIVE",
        "body": body,
        "path": path,
        "legacy_finding_id": legacy_id,
    }
    normalized.update(anchors)
    if isinstance(existing_code, str) and existing_code.strip():
        normalized["existing_code"] = existing_code.strip("\n")
    if start is not None:
        normalized["line_start"] = start
    if end is not None:
        normalized["line_end"] = end
    # Only a valid S1-S5 claim with complete evidence is stored; an invalid or missing claim
    # leaves the record without a severity so the gate holds it for adjudication.
    normalized.update(_severity_record_fields(normalized, _finding_claim_fields(finding)))
    return normalized


def _location_anchor_fingerprint(base_id: str, finding: Mapping[str, Any]) -> str:
    start = finding.get("line_start")
    end = finding.get("line_end")
    key = f"{base_id}|{start if start is not None else ''}|{end if end is not None else ''}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def normalize_findings(findings: Iterable[Finding | Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize and de-duplicate current structured findings deterministically.

    Two distinct findings can share one anchor tuple (same path, symbol, rule and cause) at
    different lines. Giving both the same finding_id would silently drop the second, so a
    colliding group is keyed by the anchor plus the quoted line range (``anchor_base_id``
    keeps the shared tuple), and only truly identical duplicates collapse.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for finding in findings or []:
        normalized = normalize_finding(finding)
        if normalized is not None:
            grouped.setdefault(normalized["finding_id"], []).append(normalized)
    by_id: dict[str, dict[str, Any]] = {}
    for base_id, group in grouped.items():
        if len(group) == 1:
            by_id[base_id] = group[0]
            continue
        for item in group:
            item["anchor_base_id"] = base_id
            item["finding_id"] = _location_anchor_fingerprint(base_id, item)
        for item in group:
            by_id.setdefault(item["finding_id"], item)
    return [by_id[finding_id] for finding_id in sorted(by_id)]


def _valid_observations(value: Any) -> bool:
    if not isinstance(value, list) or len(value) > MAX_SEVERITY_OBSERVATIONS:
        return False
    for item in value:
        if not isinstance(item, dict):
            return False
        if item.get("disposition") not in _OBSERVATION_DISPOSITIONS:
            return False
        if not isinstance(item.get("observed_at"), str) or not item["observed_at"]:
            return False
        for key, raw in item.items():
            if not isinstance(key, str) or not isinstance(raw, str) or not raw:
                return False
            if len(raw) > MAX_OBSERVATION_TEXT_CHARS:
                return False
    return True


def _append_severity_observation(record: dict[str, Any], *, disposition: str, timestamp: str,
                                 severity: Any = None, impact_class: Any = None,
                                 evidence_hash: Any = None, head_sha: Any = None,
                                 problems: Iterable[str] = ()) -> None:
    """Record one differing or accepted severity observation on the finding, capped.

    Observations are kept for adjudication: a refused downgrade or a reclassification of
    unchanged evidence never overwrites the accepted severity, but the model's claim is
    preserved next to it.
    """
    observations = record.get("severity_observations")
    if not isinstance(observations, list):
        observations = []
    observation = {"disposition": disposition, "observed_at": timestamp}
    candidates = {
        "severity": severity,
        "impact_class": impact_class,
        "evidence_hash": evidence_hash,
        "head_sha": head_sha,
        "problems": ",".join(str(problem) for problem in problems),
    }
    for key, value in candidates.items():
        if isinstance(value, str) and value.strip():
            observation[key] = value.strip()[:MAX_OBSERVATION_TEXT_CHARS]
    observations.append(observation)
    record["severity_observations"] = observations[-MAX_SEVERITY_OBSERVATIONS:]


def _is_valid_state(state: Any) -> bool:
    if not isinstance(state, dict):
        return False
    if state.get("schema_version") != STATE_SCHEMA_VERSION:
        return False
    if not isinstance(state.get("findings"), list) or not isinstance(state.get("last_run"), dict):
        return False
    finding_ids = set()
    for finding in state["findings"]:
        if not isinstance(finding, dict):
            return False
        if finding.get("state") not in _VALID_STATES:
            return False
        finding_id = finding.get("finding_id")
        if not isinstance(finding_id, str) or not finding_id or finding_id in finding_ids:
            return False
        finding_ids.add(finding_id)
        reopened_count = finding.get("reopened_count", 0)
        if type(reopened_count) is not int or reopened_count < 0:
            return False
        for key in ("path", "body"):
            if not isinstance(finding.get(key), str) or not finding[key]:
                return False
        for key in ("legacy_finding_id", "anchor_base_id", *ANCHOR_FIELDS, "existing_code",
                    "resolution_evidence", "severity_evidence_hash"):
            if key in finding and (not isinstance(finding[key], str) or not finding[key]):
                return False
        if any(key in finding for key in _SEVERITY_RECORD_KEYS):
            # A stored severity claim must be valid and match its recomputed evidence hash.
            # Legacy records without a severity claim stay readable (v1 compatibility).
            assessment = assess_finding(finding)
            if not assessment.valid or finding.get("severity") != assessment.severity:
                return False
            if finding.get("severity_evidence_hash") != assessment.evidence_hash:
                return False
        observations = finding.get("severity_observations")
        if observations is not None and not _valid_observations(observations):
            return False
        anchors = _record_anchor_values(finding)
        if anchors:
            anchor_id = _anchor_fingerprint(str(finding["path"]), anchors)
            base_id = finding.get("anchor_base_id")
            if base_id is not None:
                if base_id != anchor_id or finding_id != _location_anchor_fingerprint(base_id, finding):
                    return False
            elif finding_id != anchor_id:
                return False
    return True


def parse_review_state(comment_body: str) -> ParsedReviewState:
    """Parse the versioned state marker, treating malformed state as unsafe."""
    body = comment_body or ""
    namespace_count = body.count(_STATE_MARKER_NAMESPACE)
    if namespace_count == 0:
        return ParsedReviewState(None, present=False, valid=True)
    if namespace_count != 1:
        return ParsedReviewState(None, present=True, valid=False)
    matches = list(_STATE_MARKER_RE.finditer(body))
    if len(matches) != 1:
        return ParsedReviewState(None, present=True, valid=False)
    match = matches[0]
    try:
        version = int(match.group("version"))
        state = json.loads(match.group("payload"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return ParsedReviewState(None, present=True, valid=False)
    if version != STATE_SCHEMA_VERSION or not _is_valid_state(state):
        return ParsedReviewState(None, present=True, valid=False)
    return ParsedReviewState(state, present=True, valid=True)


def split_review_state_marker(comment_body: str) -> tuple[str, str]:
    raw = comment_body or ""
    body = raw.rstrip()
    start = body.rfind(_STATE_MARKER_NAMESPACE)
    match = _STATE_MARKER_RE.fullmatch(body, start) if start >= 0 else None
    # a payload holding "-->" would end the hidden comment early and show the rest
    if (match is None or "-->" in match.group("payload") or "--!>" in match.group("payload")
            or not parse_review_state(match.group()).valid):
        return raw, ""
    return body[:start].rstrip(), match.group()


def serialize_review_state(state: Mapping[str, Any]) -> str:
    """Serialize state deterministically so repeated updates are diffable."""
    if not _is_valid_state(state):
        raise ValueError("Invalid review finding state")
    payload = json.dumps(state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    # An HTML comment ends at the first "-->" or "--!>", and a finding quotes whatever the
    # diff contains. Escaping the ">" keeps the marker one comment; json.loads decodes the
    # escape, so the finding round-trips unchanged.
    payload = payload.replace("-->", "--\\u003e").replace("--!>", "--!\\u003e")
    # Keep marker-like JSON text from being counted as another state block.
    payload = payload.replace("<!--", "\\u003c!--")
    return f"<!-- pr-agent-review-state:v{STATE_SCHEMA_VERSION}\n{payload}\n-->"


def _retained_findings(
    findings: Iterable[dict[str, Any]],
    max_resolved_findings: int,
) -> list[dict[str, Any]]:
    active = [finding for finding in findings if finding["state"] == "ACTIVE"]
    resolved = [finding for finding in findings if finding["state"] == "RESOLVED"]
    resolved.sort(
        key=lambda finding: (
            str(finding.get("resolved_at") or ""),
            str(finding["finding_id"]),
        ),
        reverse=True,
    )
    return sorted(
        active + resolved[:max(0, max_resolved_findings)],
        key=lambda finding: finding["finding_id"],
    )


def normalize_state_path(value: object) -> str:
    text = str(value or "").strip().strip(chr(96)).lstrip("/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _previous_legacy_id(record: Mapping[str, Any]) -> str:
    legacy = record.get("legacy_finding_id")
    if isinstance(legacy, str) and legacy:
        return legacy
    return _legacy_fingerprint(str(record.get("path") or ""), str(record.get("body") or ""))


def _record_anchor_values(record: Mapping[str, Any]) -> dict[str, str]:
    values = {}
    for key in ANCHOR_FIELDS:
        text = _normalize_anchor_text(record.get(key))
        if text:
            values[key] = text
    return values


def _finding_has_anchor(finding: Mapping[str, Any]) -> bool:
    return bool(_record_anchor_values(finding))


def _finding_range(record: Mapping[str, Any]) -> tuple[int | None, int | None]:
    start = _as_line(record.get("line_start"))
    end = _as_line(record.get("line_end")) or start
    return start, end


def _near_line_ranges(left: tuple[int | None, int | None], right: tuple[int | None, int | None],
                      tolerance: int = 3) -> bool:
    left_start, left_end = left
    right_start, right_end = right
    if left_start is None and right_start is None:
        return True
    if left_start is None or right_start is None:
        return False
    left_end = left_end or left_start
    right_end = right_end or right_start
    return left_start <= right_end + tolerance and right_start <= left_end + tolerance


def _match_current_to_previous(
    previous_findings: list[dict[str, Any]],
    current: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, str], set[str], set[str]]:
    """Pair current findings with stored ones by anchor/legacy identity, never silently.

    Returns (matches, match_kind, ambiguous_current_ids, migrated_current_ids). A current
    finding whose plausible matches point at more than one stored record, or a stored record
    claimed by more than one current finding, is ambiguous: it stays unmatched and is
    reported. A current finding with an anchor that only matches a pre-anchor stored record
    by nearby location is migrated to the anchor identity and reported as ambiguous too.
    """
    previous_by_id = {finding["finding_id"]: finding for finding in previous_findings}
    legacy_previous = [finding for finding in previous_findings if not _record_anchor_values(finding)]
    # The prose fingerprint is a fallback for reading pre-anchor state only. An anchored record
    # is matched by its anchor identity (or its anchor tuple plus location), never by prose:
    # otherwise changed anchors with identical prose would leave finding_id out of sync with
    # the stored anchor fields.
    previous_by_legacy: dict[str, list[dict[str, Any]]] = {}
    for finding in legacy_previous:
        previous_by_legacy.setdefault(_previous_legacy_id(finding), []).append(finding)

    matches: dict[str, dict[str, Any]] = {}
    match_kind: dict[str, str] = {}
    ambiguous: set[str] = set()
    for finding in current:
        finding_id = finding["finding_id"]
        candidates: dict[str, str] = {}
        previous = previous_by_id.get(finding_id)
        if previous is not None:
            candidates[previous["finding_id"]] = "id"
        for previous in previous_by_legacy.get(finding["legacy_finding_id"], []):
            candidates.setdefault(previous["finding_id"], "legacy")
        if _finding_has_anchor(finding):
            for previous in legacy_previous:
                if previous["finding_id"] in candidates or previous.get("path") != finding["path"]:
                    continue
                if _near_line_ranges(_finding_range(previous), _finding_range(finding)):
                    candidates.setdefault(previous["finding_id"], "location")
            current_base_id = finding.get("anchor_base_id") or finding_id
            exact_matches = []
            near_matches = []
            for previous in previous_findings:
                if previous["finding_id"] in candidates or not _finding_has_anchor(previous):
                    continue
                previous_base_id = previous.get("anchor_base_id") or previous["finding_id"]
                if previous_base_id != current_base_id:
                    continue
                if _finding_range(previous) == _finding_range(finding):
                    exact_matches.append(previous)
                elif _near_line_ranges(_finding_range(previous), _finding_range(finding)):
                    near_matches.append(previous)
            # Only the same location is the same defect. An exact id or exact range match
            # suppresses near-tolerance candidates; near records are used only when nothing
            # exact matched, so two colliding findings within tolerance do not turn ambiguous
            # when both are reported again.
            for previous in exact_matches:
                candidates.setdefault(previous["finding_id"], "anchor")
            if not candidates:
                for previous in near_matches:
                    candidates.setdefault(previous["finding_id"], "anchor")
        if not candidates:
            continue
        if len(candidates) > 1:
            ambiguous.add(finding_id)
            continue
        previous_id, kind = next(iter(candidates.items()))
        matches[finding_id] = previous_by_id[previous_id]
        match_kind[finding_id] = kind

    claimed: dict[str, list[str]] = {}
    for finding_id, previous in matches.items():
        claimed.setdefault(previous["finding_id"], []).append(finding_id)
    for finding_ids in claimed.values():
        if len(finding_ids) > 1:
            for finding_id in finding_ids:
                ambiguous.add(finding_id)
                matches.pop(finding_id, None)
                match_kind.pop(finding_id, None)

    current_by_id = {finding["finding_id"]: finding for finding in current}
    migrated = {
        finding_id for finding_id, previous in matches.items()
        if not _record_anchor_values(previous) and _finding_has_anchor(current_by_id[finding_id])
    }
    return matches, match_kind, ambiguous, migrated


def history_matching_ids(
    previous_findings: Iterable[Mapping[str, Any]],
    candidates: Iterable[Mapping[str, Any]],
) -> set[str]:
    """Current finding ids among ``candidates`` that match stored history by any identity rule.

    Uses the same matcher as reconciliation, so a cut candidate matching a stored record by
    anchor, legacy fingerprint or nearby location is a known finding, not an absent one.
    Ambiguous candidates are included too, so reconciliation can report them instead of
    resolving the stored record. Inputs are expected to be normalized findings.
    """
    previous = [finding for finding in previous_findings
                if isinstance(finding, Mapping) and isinstance(finding.get("finding_id"), str)]
    current = [finding for finding in candidates
               if isinstance(finding, Mapping) and isinstance(finding.get("finding_id"), str)
               and isinstance(finding.get("legacy_finding_id"), str) and isinstance(finding.get("path"), str)]
    if not previous or not current:
        return set()
    matches, _match_kind, ambiguous, _migrated = _match_current_to_previous(previous, current)
    return set(matches) | set(ambiguous)


def same_head_absence_evidence(record: Mapping[str, Any], diff_file: Any) -> str | None:
    """Return deterministic evidence that an ACTIVE finding's trigger is absent at the current head.

    Used only by the verified same-head path. Evidence is positive, never the model's
    omission: the quoted defective code (`existing_code`) no longer appears at the anchor or
    in the file, or the anchor symbol no longer exists in the file, or the cited anchor line
    is beyond the current file. When the quoted code or symbol is still present there is no
    evidence (None) and the finding stays ACTIVE.
    """
    if diff_file is None or getattr(diff_file, "content_fetch_failed", False):
        return None
    head = getattr(diff_file, "head_file", "") or ""
    head_complete = bool(head) and getattr(diff_file, "head_file_is_complete", True) is not False
    if not head_complete:
        # Partial content, empty head_file or patch hunks cannot establish absence from the
        # whole file; only complete head content is positive evidence.
        return None
    existing_code = record.get("existing_code")
    start, end = _finding_range(record)
    if (
        isinstance(existing_code, str)
        and existing_code.strip()
        and len(existing_code) <= MAX_EXISTING_CODE_CHARS
    ):
        quoted = [line.rstrip(" \t") for line in existing_code.replace("\r\n", "\n").strip("\n").split("\n")]
        file_lines = head.replace("\r\n", "\n").split("\n")
        if start is not None and end is not None and 1 <= start <= end <= len(file_lines):
            anchored = [line.rstrip(" \t") for line in file_lines[start - 1:end]]
            if anchored == quoted:
                return None
        if _contains_code_block(head, quoted):
            return None
        return "quoted-code-absent"
    symbol = record.get("anchor_symbol")
    if isinstance(symbol, str) and symbol.strip() and len(symbol.strip()) <= MAX_ANCHOR_SYMBOL_CHARS:
        # Stored anchor symbols are normalized to lowercase; match the source case-insensitively
        # so a present camelCase symbol is never reported absent.
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(symbol.strip())}(?![A-Za-z0-9_])", head, re.IGNORECASE):
            return None
        return "anchor-symbol-absent"
    if start is not None:
        line_count = 0 if not head.strip("\n") else len(head.replace("\r\n", "\n").rstrip("\n").split("\n"))
        if start > line_count:
            return "anchor-range-missing"
    return None


def _contains_code_block(haystack: str, block: list[str]) -> bool:
    if not block:
        return False
    lines = haystack.replace("\r\n", "\n").split("\n")
    width = len(block)
    for index in range(len(lines) - width + 1):
        if all(lines[index + offset].rstrip(" \t") == block[offset] for offset in range(width)):
            return True
    return False


def _has_reopen_evidence(previous: Mapping[str, Any], head_sha: object, previous_head_sha: object) -> bool:
    """Reopen only when the reviewed head is known and differs from where it was resolved.

    A RESOLVED record is re-detected at its anchor by a fresh review. That is evidence the
    defect is present now, but it reopens history only when the code has moved on since the
    resolution head; on the same head (or with no known head) it is a contradiction that must
    keep history and report ambiguity.
    """
    current = head_sha.strip() if isinstance(head_sha, str) else ""
    if not current:
        return False
    resolved_head = previous.get("resolved_head_sha")
    basis = resolved_head.strip() if isinstance(resolved_head, str) and resolved_head.strip() else ""
    if not basis and isinstance(previous_head_sha, str):
        basis = previous_head_sha.strip()
    return bool(basis) and basis != current


def _current_claims(raw_findings: list[Finding | Mapping[str, Any]],
                    current: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Map each normalized current finding id to the raw severity claim it was reported with."""
    current_ids = {finding["finding_id"] for finding in current}
    groups: dict[str, list[dict[str, Any]]] = {}
    for finding in current:
        base_id = finding.get("anchor_base_id") or finding["finding_id"]
        groups.setdefault(base_id, []).append(finding)
    claims_by_id: dict[str, dict[str, str]] = {}
    for raw in raw_findings:
        normalized = normalize_finding(raw)
        if normalized is None:
            continue
        claims = _finding_claim_fields(raw)
        if not claims:
            continue
        finding_id = normalized["finding_id"]
        group = groups.get(finding_id)
        if group and len(group) > 1:
            match = next((item for item in group
                          if item.get("line_start") == normalized.get("line_start")
                          and item.get("line_end") == normalized.get("line_end")), None)
            if match is None:
                continue
            finding_id = match["finding_id"]
        elif finding_id not in current_ids:
            continue
        claims_by_id.setdefault(finding_id, claims)
    return claims_by_id


def _restore_previous_severity(record: dict[str, Any], previous: Mapping[str, Any]) -> None:
    for key in (*_SEVERITY_RECORD_KEYS, "severity_evidence_hash"):
        if key in previous:
            record[key] = previous[key]
        else:
            record.pop(key, None)


def _apply_severity_transition(
    record: dict[str, Any],
    current_finding: Mapping[str, Any],
    previous: Mapping[str, Any] | None,
    claims: Mapping[str, str] | None,
    *,
    timestamp: str,
    head_sha: str,
) -> str | None:
    """Apply the S1-S5 stability rules after current finding fields were merged into record.

    Returns 'migrated', 'upgrade', 'conflict', 'invalid', or None. The accepted severity is
    only ever raised on materially different (re-fingerprinted) evidence; a downgrade or a
    reclassification of unchanged evidence keeps the accepted severity, records the claim and
    holds the run for adjudication.
    """
    claim_values = claims or {}
    has_claim = bool(claims)
    # Assess the claim as reported (the normalized finding only keeps a valid claim).
    assessment = assess_finding({**current_finding, **claim_values} if has_claim else current_finding)
    if previous is None:
        if assessment.valid or not has_claim:
            return None
        _append_severity_observation(
            record, disposition="conflict", timestamp=timestamp,
            severity=claim_values.get("severity"), impact_class=claim_values.get("impact_class"),
            head_sha=head_sha, problems=assessment.problems,
        )
        return "invalid"
    previous_severity = previous.get("severity")
    valid_previous = (
        previous_severity
        if previous_severity in SEVERITIES and assess_finding(previous).valid
        else None
    )
    if not assessment.valid:
        if not has_claim:
            # The review repeated the finding without a severity claim (legacy-style input):
            # a previously accepted severity stays, a legacy record stays without one.
            return None
        _restore_previous_severity(record, previous)
        _append_severity_observation(
            record, disposition="conflict", timestamp=timestamp,
            severity=claim_values.get("severity"), impact_class=claim_values.get("impact_class"),
            head_sha=head_sha, problems=assessment.problems,
        )
        return "invalid"
    if valid_previous is None:
        _append_severity_observation(
            record, disposition="migrated", timestamp=timestamp,
            severity=assessment.severity, impact_class=assessment.impact_class,
            evidence_hash=assessment.evidence_hash, head_sha=head_sha,
        )
        return "migrated"
    direction = compare_severity(valid_previous, assessment.severity)
    if direction == "same":
        return None
    previous_hash = previous.get("severity_evidence_hash")
    if direction == "upgrade" and previous_hash and assessment.evidence_hash != previous_hash:
        _append_severity_observation(
            record, disposition="upgrade", timestamp=timestamp,
            severity=assessment.severity, impact_class=assessment.impact_class,
            evidence_hash=assessment.evidence_hash, head_sha=head_sha,
        )
        return "upgrade"
    _restore_previous_severity(record, previous)
    _append_severity_observation(
        record, disposition="conflict", timestamp=timestamp,
        severity=assessment.severity, impact_class=assessment.impact_class,
        evidence_hash=assessment.evidence_hash, head_sha=head_sha,
    )
    return "conflict"


def reconcile_review_findings(
    previous_state: Mapping[str, Any] | None,
    current_findings: Iterable[Finding | Mapping[str, Any]],
    *,
    allow_resolution: bool,
    excluded_files: Iterable[str] | None = None,
    deleted_files: Iterable[str] | None = None,
    head_sha: str = "",
    run_id: str = "",
    timestamp: str | None = None,
    max_resolved_findings: int = DEFAULT_MAX_RESOLVED_FINDINGS,
    verified_same_head: bool = False,
    same_head_evidence: Mapping[str, str] | None = None,
) -> ReconciliationResult:
    """Reconcile current structured findings against the previous state.

    Resolution is deliberately conservative. The caller must only pass
    allow_resolution=True for a successful, complete full review, and the
    previous and current reviewed HEADs must both be known and different.
    Findings are paired with history by anchor identity, falling back to the legacy prose
    fingerprint and, for pre-anchor records, a nearby-location migration. Ambiguous pairs
    are reported and block resolution for the run instead of being merged or dropped.
    """
    now = _timestamp(timestamp)
    raw_current = list(current_findings or ())
    current = normalize_findings(raw_current)
    claims_by_id = _current_claims(raw_current, current)
    previous_findings = list((previous_state or {}).get("findings", []))
    previous_last_run = (previous_state or {}).get("last_run", {})
    previous_head_sha = (
        previous_last_run.get("head_sha", "")
        if isinstance(previous_last_run, Mapping)
        else ""
    )
    heads_known = (
        isinstance(previous_head_sha, str)
        and bool(previous_head_sha.strip())
        and isinstance(head_sha, str)
        and bool(head_sha.strip())
    )
    different_head = heads_known and previous_head_sha != head_sha
    same_head = heads_known and previous_head_sha == head_sha
    resolution_allowed = allow_resolution and different_head
    evidence_map = same_head_evidence if isinstance(same_head_evidence, Mapping) else {}
    deleted = sorted({
        normalized
        for path in (deleted_files or ())
        if (normalized := normalize_state_path(path))
    })
    deleted_set = set(deleted)
    previous_by_id = {finding["finding_id"]: finding for finding in previous_findings}
    current_by_id = {finding["finding_id"]: finding for finding in current}
    matches, match_kind, ambiguous_current, migrated = _match_current_to_previous(previous_findings, current)
    # Only nearby-location migration is a guess; it is reported as ambiguous and holds resolution.
    location_migrations = {finding_id for finding_id in migrated if match_kind.get(finding_id) == "location"}
    ambiguous_ids = set(ambiguous_current) | location_migrations
    reconciled: dict[str, dict[str, Any]] = {}
    resolved_ids: list[str] = []
    reopened_ids: list[str] = []
    severity_migrated_ids: list[str] = []
    severity_upgraded_ids: list[str] = []
    severity_conflict_ids: list[str] = []
    severity_invalid_ids: list[str] = []
    changed = previous_state is None and bool(current)
    handled_previous_ids = {previous["finding_id"] for previous in matches.values()}

    for finding_id, current_finding in current_by_id.items():
        previous = matches.get(finding_id)
        if previous is None:
            if finding_id in ambiguous_current and finding_id in previous_by_id:
                # Ambiguous identity against a stored record: keep history intact, add nothing.
                handled_previous_ids.add(finding_id)
                reconciled[finding_id] = copy.deepcopy(previous_by_id[finding_id])
                continue
            record = dict(current_finding)
            record.update(first_seen=now, last_seen=now)
            changed = True
        else:
            record = copy.deepcopy(previous)
            old_state = record.get("state")
            if old_state == "RESOLVED" and not (
                match_kind[finding_id] != "location"
                and _has_reopen_evidence(previous, head_sha, previous_head_sha)
            ):
                # A fresh review reported a finding stored as resolved without evidence the
                # defect returned since the resolution head: keep history and surface the conflict.
                ambiguous_ids.add(previous["finding_id"])
                reconciled[previous["finding_id"]] = record
                continue
            keep_previous_identity = (
                (match_kind[finding_id] == "legacy" and finding_id not in migrated)
                or match_kind[finding_id] == "anchor"
            )
            if keep_previous_identity:
                record.update({
                    key: value for key, value in current_finding.items()
                    if key not in ("finding_id", "anchor_base_id")
                })
            else:
                record.update(current_finding)
                if previous["finding_id"] != finding_id:
                    record["migrated_from"] = previous["finding_id"]
            record["state"] = "ACTIVE"
            record["last_seen"] = now
            if old_state == "RESOLVED":
                record["reopened_at"] = now
                record["reopened_count"] = int(record.get("reopened_count", 0)) + 1
                reopened_ids.append(finding_id)
        outcome = _apply_severity_transition(
            record, current_finding, previous, claims_by_id.get(finding_id),
            timestamp=now, head_sha=head_sha,
        )
        if outcome == "migrated":
            severity_migrated_ids.append(finding_id)
        elif outcome == "upgrade":
            severity_upgraded_ids.append(finding_id)
        elif outcome == "conflict":
            severity_conflict_ids.append(finding_id)
        elif outcome == "invalid":
            severity_invalid_ids.append(finding_id)
        if previous is not None and record != previous:
            changed = True
        if head_sha:
            record["last_seen_head_sha"] = head_sha
        reconciled[record["finding_id"]] = record

    incomplete = bool(ambiguous_ids)
    resolved_allowed = resolution_allowed and not incomplete
    unverified_ids: list[str] = []
    for finding_id, previous in previous_by_id.items():
        if finding_id in handled_previous_ids or finding_id in reconciled:
            continue
        record = copy.deepcopy(previous)
        if record.get("state") == "ACTIVE":
            evidence = None
            should_resolve = resolved_allowed
            finding_path = normalize_state_path(record.get("path"))
            if finding_path in deleted_set:
                # Deleted source is recorded metadata, not an omission: the whole file is gone.
                evidence = "file-deleted"
                should_resolve = True
            if (
                not should_resolve
                and verified_same_head
                and allow_resolution
                and same_head
                and not incomplete
            ):
                candidate = evidence_map.get(finding_id)
                if isinstance(candidate, str) and candidate.strip() in SAME_HEAD_ABSENCE_EVIDENCE_CODES:
                    evidence = candidate.strip()
                    should_resolve = True
                else:
                    unverified_ids.append(finding_id)
            if should_resolve:
                record["state"] = "RESOLVED"
                record["resolved_at"] = now
                if head_sha:
                    record["resolved_head_sha"] = head_sha
                if run_id:
                    record["resolution_run_id"] = run_id
                if evidence:
                    record["resolution_evidence"] = evidence
                resolved_ids.append(finding_id)
                changed = True
        reconciled[finding_id] = record

    incomplete = (
        bool(ambiguous_ids)
        or bool(unverified_ids)
        or bool(severity_conflict_ids)
        or bool(severity_invalid_ids)
    )
    excluded = sorted({str(path) for path in (excluded_files or []) if path})
    complete = bool(allow_resolution) and not incomplete
    last_run = {
        "complete": complete,
        "deleted_files": deleted,
        "excluded_files": excluded,
        "head_sha": head_sha,
        "kind": "full" if complete else "partial",
        "run_id": run_id,
    }
    if ambiguous_ids:
        last_run["ambiguous_matches"] = sorted(ambiguous_ids)
    if unverified_ids:
        last_run["same_head_unverified"] = sorted(unverified_ids)
    if severity_conflict_ids:
        last_run["severity_conflicts"] = sorted(severity_conflict_ids)
    if severity_invalid_ids:
        last_run["severity_invalid"] = sorted(severity_invalid_ids)
    state = {
        "schema_version": STATE_SCHEMA_VERSION,
        "findings": _retained_findings(reconciled.values(), max_resolved_findings),
        "last_run": last_run,
    }
    if previous_state is not None and state["findings"] != previous_state.get("findings", []):
        changed = True
    if previous_state is not None and state["last_run"] != previous_last_run:
        changed = True
    return ReconciliationResult(
        state=state,
        changed=changed,
        resolved_ids=tuple(sorted(resolved_ids)),
        reopened_ids=tuple(sorted(reopened_ids)),
        ambiguous_ids=tuple(sorted(ambiguous_ids)),
        migrated_ids=tuple(sorted(migrated)),
        unverified_ids=tuple(sorted(unverified_ids)),
        incomplete=incomplete,
        severity_migrated_ids=tuple(sorted(severity_migrated_ids)),
        severity_upgraded_ids=tuple(sorted(severity_upgraded_ids)),
        severity_conflict_ids=tuple(sorted(severity_conflict_ids)),
        severity_invalid_ids=tuple(sorted(severity_invalid_ids)),
    )


def _previous_finding_entry(finding: Mapping[str, Any]) -> dict[str, Any]:
    match = _FINDING_HEADER_RE.fullmatch(finding["body"])
    return {
        "state": finding["state"].lower(),
        "relevant_file": finding["path"],
        "start_line": finding.get("line_start"),
        "end_line": finding.get("line_end"),
        "issue_header": match.group("header") if match else "",
        "issue_content": match.group("content") if match else finding["body"],
    }


def render_previous_findings(
    state: Mapping[str, Any] | None,
    max_chars: int,
) -> str:
    """Return ACTIVE stored findings as a JSON block for auxiliary views, empty when none fit.

    Only ACTIVE records are ever rendered: RESOLVED and dismissed entries are never shown to a
    model. The primary review prompt no longer includes this block at all; reconciliation
    happens locally against history. Each finding is split back into the `issue_header` and
    `issue_content` the model emitted. The block stays within `max_chars` (0 disables it).
    """
    if max_chars <= 0:
        return ""
    active = [
        finding for finding in (state or {}).get("findings", [])
        if isinstance(finding, Mapping) and finding.get("state") == "ACTIVE"
        and isinstance(finding.get("body"), str)
    ]
    active.sort(key=lambda finding: str(finding.get("last_seen") or ""), reverse=True)
    entries = []
    context_chars = 2  # JSON array brackets.
    for finding in active:
        entry = _previous_finding_entry(finding)
        entry_chars = len(json.dumps([entry], ensure_ascii=False, indent=2)) - 2
        if context_chars + entry_chars <= max_chars:
            entries.append(entry)
            context_chars += entry_chars
    return json.dumps(entries, ensure_ascii=False, indent=2) if entries else ""


def _render_resolved_section(state: Mapping[str, Any]) -> str:
    resolved = [finding for finding in state.get("findings", []) if finding.get("state") == "RESOLVED"]
    if not resolved:
        return ""
    resolved.sort(
        key=lambda finding: (
            str(finding.get("resolved_at") or ""),
            str(finding.get("finding_id") or ""),
        ),
        reverse=True,
    )
    lines = [
        "<details>",
        f"<summary>✅ {t('review.resolved_findings')}</summary>",
        "",
    ]
    for finding in resolved:
        location = _location_code_span(_finding_location(finding))
        body = finding["body"]
        if body.startswith(_STORED_POSSIBLE_ISSUE_HEADER):
            body = f"**{t('review.possible_issue')}**\n\n{body.removeprefix(_STORED_POSSIBLE_ISSUE_HEADER)}"
        lines.extend([f"### {location}", "", body, ""])
    lines.extend(["</details>", ""])
    return "\n".join(lines).rstrip()


def _finding_location(finding: Mapping[str, Any]) -> str:
    location = str(finding.get("path") or "")
    start = finding.get("line_start")
    if start:
        location += f":{start}"
        end = finding.get("line_end")
        if end and end != start:
            location += f"-{end}"
    return location


def _location_code_span(location: str) -> str:
    # Keep repository-controlled filenames inside one Markdown code span, the way the
    # review coverage footer does. A path containing the state-marker opener must not
    # survive raw: append_review_state would treat it as the hidden marker and cut the
    # rest of the review.
    return _markdown_code_span(location.replace("<!--", "<\\!"))


def render_lifecycle_summary(
    previous_state: Mapping[str, Any] | None,
    result: ReconciliationResult | None,
) -> str:
    """Render the 'since the last review' delta for the top of a review body.

    Deterministic rendering of what reconciliation already computed: how many findings
    were open on the previous HEAD, which the pushes since then addressed, which
    reappeared after an earlier resolution, and how many remain open or are new. No
    section on a first review or when nothing changed in either direction; zero-count
    lines are omitted. Reconciled state keeps RESOLVED records for the resolved
    section, so only ACTIVE records count as present here.
    """
    if previous_state is None or result is None:
        return ""
    previous_findings = [
        finding for finding in (previous_state or {}).get("findings", []) if isinstance(finding, Mapping)
    ]
    previous_by_id = {finding.get("finding_id"): finding for finding in previous_findings}
    previous_active_ids = [
        finding.get("finding_id")
        for finding in previous_findings
        if finding.get("state") == "ACTIVE"
    ]
    current_ids = [
        finding.get("finding_id")
        for finding in result.state.get("findings", [])
        if isinstance(finding, Mapping) and finding.get("state") == "ACTIVE"
    ]
    resolved = [finding_id for finding_id in result.resolved_ids if finding_id in previous_by_id]
    reopened_ids = set(result.reopened_ids)
    reopened = [finding_id for finding_id in result.reopened_ids if finding_id in previous_by_id]
    result_by_id = {
        finding.get("finding_id"): finding
        for finding in result.state.get("findings", [])
        if isinstance(finding, Mapping)
    }
    new_ids = [finding_id for finding_id in current_ids if finding_id not in previous_by_id]
    still_open = [
        finding_id
        for finding_id in previous_active_ids
        if finding_id in current_ids and finding_id not in reopened_ids
    ]
    incomplete_ids = list(dict.fromkeys([*result.ambiguous_ids, *result.unverified_ids]))
    if not (resolved or reopened or new_ids or incomplete_ids):
        return ""
    lines = []
    if previous_active_ids:
        header_key = (
            "review.lifecycle_header_single" if len(previous_active_ids) == 1 else "review.lifecycle_header"
        )
        lines.extend([t(header_key, count=len(previous_active_ids)), ""])
    if resolved:
        items = ", ".join(
            _location_code_span(_finding_location(previous_by_id[f])) for f in resolved if f in previous_by_id
        )
        lines.append(t("review.lifecycle_addressed", count=len(resolved), items=items))
    if reopened:
        items = ", ".join(
            _location_code_span(_finding_location(previous_by_id[f])) for f in reopened if f in previous_by_id
        )
        lines.append(t("review.lifecycle_reappeared", count=len(reopened), items=items))
    if still_open:
        lines.append(t("review.lifecycle_still_open", count=len(still_open)))
    if new_ids:
        lines.append(t("review.lifecycle_new", count=len(new_ids)))
    if incomplete_ids:
        items = ", ".join(
            _location_code_span(_finding_location(record))
            for record in (
                previous_by_id.get(finding_id) or result_by_id.get(finding_id)
                for finding_id in incomplete_ids
            )
            if isinstance(record, Mapping)
        )
        lines.append(t("review.lifecycle_incomplete", count=len(incomplete_ids), items=items))
    return "\n".join(lines)


def append_review_state(
    review_body: str,
    state: Mapping[str, Any],
    max_chars: int | None = None,
) -> str:
    """Append the resolved section and hidden marker within an optional limit.

    The optional limit is reserved for the complete hidden marker.
    """
    raw_body = review_body or ""
    namespace_count = raw_body.count(_STATE_MARKER_NAMESPACE)
    if namespace_count == 1:
        body = _STATE_MARKER_RE.sub("", raw_body).rstrip()
        if _STATE_MARKER_NAMESPACE in body:
            body = body.split(_STATE_MARKER_NAMESPACE, 1)[0].rstrip()
    elif namespace_count > 1:
        body = raw_body.split(_STATE_MARKER_NAMESPACE, 1)[0].rstrip()
    else:
        body = raw_body.rstrip()
    # Resolved finding prose may quote the marker after the incoming body was cleaned.
    resolved_section = _render_resolved_section(state).replace(
        _STATE_MARKER_NAMESPACE, _STATE_MARKER_NAMESPACE.replace("<!--", r"<\!--", 1)
    )
    human_body = "\n\n".join(
        section
        for section in (body, resolved_section)
        if section
    )
    marker = serialize_review_state(state)
    if max_chars is not None:
        if not isinstance(max_chars, int) or max_chars < len(marker) + 1:
            raise ValueError(
                "Comment limit is too small for the persistent "
                "review state marker"
            )
        human_budget = max_chars - len(marker) - 3
        if len(human_body) > human_budget:
            if human_budget <= 0:
                human_body = ""
            elif human_budget < 3:
                human_body = human_body[:human_budget]
            else:
                human_body = human_body[: human_budget - 3] + "..."
    sections = [section for section in (human_body, marker) if section]
    return "\n\n".join(sections).rstrip() + "\n"
