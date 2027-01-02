"""Decide whether a `/review` run may approve the commit it reviewed (issue #4698)."""


def approval_allowed(*, review_completed, verdict, model_merge_recommendation, model_risk_level, is_incremental,
                     unreviewed_file_count, failed_chunk_count, partial_review_error,
                     state_blocked, incomplete_finding_state=False, active_finding_count=0) -> tuple[bool, str]:
    """Return whether the run may approve, and the first reason it may not.

    Every input must pass. Anything missing or unexpected refuses, so the caller can dismiss
    an earlier approval whenever this returns False. `incomplete_finding_state` carries the final
    finding-state reconciliation result: ambiguous matches or unverified same-head evidence
    mean a previous finding is not proven fixed, so the run cannot approve regardless of
    the computed verdict or the model's risk level. `active_finding_count` is the number
    of ACTIVE findings in the final reconciled state (or reported in this review): a clean
    recommendation contradicted by any active finding cannot approve.
    """
    if not review_completed:
        return False, "the review did not complete"
    if state_blocked:
        return False, "review finding state could not be updated"
    if incomplete_finding_state:
        return False, "review finding state is incomplete: unverified or ambiguous findings"
    if active_finding_count:
        return False, "active review findings remain unresolved"
    if verdict != "no_concerns_found":
        return False, f"computed verdict is {verdict or 'unavailable'}"
    if not model_merge_recommendation or not model_risk_level:
        return False, "the model did not return both a merge recommendation and a risk level"
    if is_incremental:
        return False, "incremental reviews do not cover the whole pull request"
    if unreviewed_file_count or failed_chunk_count or partial_review_error is not None:
        return False, "part of the diff was not reviewed"
    return True, "all approval conditions passed"
