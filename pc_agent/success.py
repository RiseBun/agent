"""Deterministic success-criteria verification.

Runs against the live screen state (candidates + foreground info) at the
moment the model emits `done`. If criteria fail, pc_agent.cloud rejects the done
and asks the model to continue. This catches the classic false-positive:
model says done because the screenshot "looks right" but the message wasn't
actually sent yet.

Three criterion types:
- foreground_process : process name matches one of expected
- recipient_visible : recipient name overlaps a candidate (substring or 2+ consecutive chars)
- text_sent         : message text appears in a non-input candidate (i.e. it's been sent, not just typed)

All checks are LENIENT: criteria are a VETO mechanism, not auto-emit. False
negatives (criteria fail when task is actually done) cost more than false
positives (criteria pass when task is incomplete), because the user gets
stuck either way but stuck-near-done is more recoverable.
"""
from __future__ import annotations

from typing import Any

from .intent import SuccessCriterion, TaskIntent


def verify_success(
    intent: TaskIntent,
    candidates: list[dict[str, Any]],
    foreground_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """Check all criteria in TaskIntent against current state.

    Returns:
      {
        "checked": bool,           # False if no criteria defined (model self-judges)
        "all_passed": bool,        # True iff every criterion passed
        "passed": [str],           # Descriptions of passed criteria
        "failed": [str],           # Descriptions of failed criteria
      }
    """
    if not intent.success_criteria:
        return {"checked": False, "all_passed": False, "passed": [], "failed": []}

    passed: list[str] = []
    failed: list[str] = []
    for crit in intent.success_criteria:
        if _check(crit, candidates, foreground_info):
            passed.append(crit.description)
        else:
            failed.append(crit.description)

    return {
        "checked": True,
        "all_passed": len(failed) == 0,
        "passed": passed,
        "failed": failed,
    }


def _check(
    crit: SuccessCriterion,
    candidates: list[dict[str, Any]],
    foreground_info: dict[str, Any] | None,
) -> bool:
    if crit.kind == "foreground_process":
        return _check_foreground_process(crit.expected, foreground_info)
    if crit.kind == "recipient_visible":
        return _check_recipient_visible(crit.expected[0] if crit.expected else "", candidates)
    if crit.kind == "text_sent":
        return _check_text_sent(crit.expected[0] if crit.expected else "", candidates)
    # Unknown kind: pass (don't block done on misconfigured criteria)
    return True


def _check_foreground_process(
    expected: tuple[str, ...],
    foreground_info: dict[str, Any] | None,
) -> bool:
    if not foreground_info or not foreground_info.get("available"):
        return False
    process = str(foreground_info.get("process_name") or "").lower()
    return process in {p.lower() for p in expected}


def _check_recipient_visible(recipient: str, candidates: list[dict[str, Any]]) -> bool:
    """Recipient name overlaps some candidate. Lenient: substring OR 2+ consecutive chars."""
    needle = _normalize(recipient)
    if not needle or len(needle) < 1:
        return False
    for c in candidates:
        haystack = _candidate_haystack(c)
        if not haystack:
            continue
        if needle in haystack:
            return True
        # 2+ consecutive chars match (handles partial OCR)
        if len(needle) >= 2:
            for i in range(len(needle) - 1):
                if needle[i:i+2] in haystack:
                    return True
    return False


def _check_text_sent(text: str, candidates: list[dict[str, Any]]) -> bool:
    """Message text appears in a candidate that's NOT an input field.

    Distinguishes 'typed in input' (input role) from 'sent in chat history'
    (text/list_item role). After Send, input clears and chat history shows
    the message — so the text appears outside any input candidate.

    For very short text (< 4 chars), require exact substring match in any
    non-input candidate.
    """
    needle = _normalize(text)
    if not needle:
        return False
    for c in candidates:
        role = str(c.get("role") or "")
        if role == "input":
            continue
        haystack = _candidate_haystack(c)
        if not haystack:
            continue
        if needle in haystack:
            return True
    return False


def _candidate_haystack(c: dict[str, Any]) -> str:
    pieces = [
        str(c.get("text") or ""),
        str(c.get("name") or ""),
    ]
    related = c.get("related_text")
    if isinstance(related, list):
        pieces.extend(str(item) for item in related if item)
    return _normalize(" ".join(pieces))


def _normalize(text: Any) -> str:
    return "".join(str(text or "").split()).lower()
