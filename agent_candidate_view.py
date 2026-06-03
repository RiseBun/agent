"""Task-conditioned candidate view for VLM planning.

The raw candidate list is intentionally broad: UIA, OCR, visual parser,
taskbar, desktop, foreground, roots, and text nodes. That breadth is useful
for diagnostics, but it is noisy for the planner. This module ranks and caps
the planning view without changing the underlying candidates used for action
resolution and trace inspection.
"""
from __future__ import annotations

import os
from typing import Any

from agent_intent import TaskIntent
from agent_policy import candidate_scope, normalize_text_for_match


MAX_PLANNING_CANDIDATES = int(os.getenv("MAX_PLANNING_CANDIDATES", "80"))

_ROLE_PRIORITY = {
    "input": 0,
    "button": 1,
    "list_item": 2,
    "menu_item": 2,
    "tab": 2,
    "link": 2,
    "checkbox": 2,
    "app_icon": 3,
    "text": 4,
    "window": 8,
    "container": 9,
}

_SOURCE_PRIORITY = {
    "uia": 0,
    "omniparser": 1,
    "ocr": 2,
}


def build_task_candidate_view(
    candidates: list[dict[str, Any]],
    intent: TaskIntent,
    task: str,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    cap = MAX_PLANNING_CANDIDATES if limit is None else limit
    if cap <= 0 or len(candidates) <= cap:
        return list(candidates)
    ranked = sorted(
        enumerate(candidates),
        key=lambda pair: _candidate_score(pair[1], intent, task, pair[0]),
    )
    return [item for _, item in ranked[:cap]]


def _candidate_score(candidate: dict[str, Any], intent: TaskIntent, task: str, index: int) -> tuple[int, int, int, int, int, float, int]:
    target_score = _target_match_score(candidate, intent, task)
    scope_score = _scope_score(candidate)
    role_score = _ROLE_PRIORITY.get(str(candidate.get("role") or ""), 7)
    source_score = _SOURCE_PRIORITY.get(str(candidate.get("source") or ""), 7)
    text_score = 0 if _candidate_text(candidate) else 1
    confidence_score = -float(candidate.get("confidence", 0.0) or 0.0)
    return target_score, scope_score, role_score, source_score, text_score, confidence_score, index


def _target_match_score(candidate: dict[str, Any], intent: TaskIntent, task: str) -> int:
    blob = _candidate_blob(candidate)
    if not blob:
        return 6

    targets = _target_terms(intent, task)
    if any(target and target in blob for target in targets):
        return 0

    if intent.message:
        recipient = normalize_text_for_match(intent.message[0])
        if _has_substantial_overlap(blob, recipient):
            return 1

    return 3 if candidate_scope(candidate) == "foreground" else 5


def _scope_score(candidate: dict[str, Any]) -> int:
    scope = candidate_scope(candidate)
    if scope == "foreground":
        return 0
    if scope == "taskbar":
        return 2
    if scope == "desktop":
        return 3
    return 1


def _target_terms(intent: TaskIntent, task: str) -> list[str]:
    terms = [task]
    if intent.requested_app:
        terms.append(intent.requested_app)
    if intent.message:
        terms.extend(intent.message)
    if intent.plan:
        terms.extend(intent.plan)
    return [normalize_text_for_match(term) for term in terms if term]


def _candidate_blob(candidate: dict[str, Any]) -> str:
    pieces = [
        _candidate_text(candidate),
        str(candidate.get("role") or ""),
        str(candidate.get("raw_role") or ""),
    ]
    related = candidate.get("related_text")
    if isinstance(related, list):
        pieces.extend(str(item) for item in related if item)
    raw = candidate.get("raw")
    if isinstance(raw, dict):
        pieces.extend(str(raw.get(key, "")) for key in ("name", "role", "source"))
    return normalize_text_for_match(" ".join(piece for piece in pieces if piece))


def _candidate_text(candidate: dict[str, Any]) -> str:
    return str(candidate.get("text") or candidate.get("name") or "")


def _has_substantial_overlap(blob: str, target: str) -> bool:
    if not blob or len(target) < 2:
        return False
    if target in blob:
        return True
    for i in range(len(target) - 1):
        if target[i:i + 2] in blob:
            return True
    return False
