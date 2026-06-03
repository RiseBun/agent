"""Formatting and history utilities used to build VLM input and feedback."""
from __future__ import annotations

import re
from typing import Any

from .policy import (
    candidate_label,
    candidate_scope,
    normalize_text_for_match,
    short_text,
)


def format_candidates(candidates: list[dict[str, Any]]) -> str:
    if not candidates:
        return "(no candidates returned)"

    lines: list[str] = []
    for item in candidates:
        bbox = item.get("bbox", {})
        center = item.get("center", {})
        text = short_text(item.get("text") or "")
        role = item.get("role") or "unknown"
        source = item.get("source") or "unknown"
        enabled = "true" if item.get("enabled", True) else "false"
        confidence = item.get("confidence", 0.0)
        lines.append(
            f'{item.get("id")} | {source} | {role} | text="{text}" | '
            f'bbox=({bbox.get("x1")},{bbox.get("y1")},{bbox.get("x2")},{bbox.get("y2")}) | '
            f'center=({center.get("x")},{center.get("y")}) | enabled={enabled} | confidence={confidence}'
        )
    return "\n".join(lines)


def ui_state_summary(candidates: list[dict[str, Any]], *, typed_text: str | None = None) -> str:
    parts: list[str] = []
    foreground_windows = [
        candidate_label(item)
        for item in candidates
        if item.get("role") == "window" and item.get("text") and candidate_scope(item) == "foreground"
    ]
    if foreground_windows:
        parts.append("foreground window: " + "; ".join(short_text(name, 90) for name in foreground_windows[:1]))

    open_windows = [
        candidate_label(item)
        for item in candidates
        if item.get("role") == "window" and item.get("text") and candidate_scope(item) == "desktop"
    ]
    if open_windows:
        parts.append("other open windows: " + "; ".join(short_text(name, 90) for name in open_windows[:3]))

    edits = [
        candidate_label(item)
        for item in candidates
        if item.get("role") == "input"
    ]
    if edits:
        parts.append("edit/document candidates: " + "; ".join(short_text(name, 90) for name in edits[:4]))

    if typed_text:
        evidence = typed_text_evidence(typed_text, candidates)
        if evidence:
            parts.append(f'typed text "{short_text(typed_text, 60)}" appears in UIA: {evidence}')

    return " | ".join(parts)


def typed_text_evidence(text: str, candidates: list[dict[str, Any]]) -> str:
    needle = normalize_text_for_match(text)
    if not needle:
        return ""
    hits: list[str] = []
    for item in candidates:
        candidate_text = item.get("text") or item.get("name") or ""
        if needle in normalize_text_for_match(candidate_text):
            hits.append(candidate_label(item))
            if len(hits) >= 3:
                break
    return "; ".join(hits)


def sanitize_history(history: list[str]) -> list[str]:
    return [sanitize_history_line(line) for line in history]


def sanitize_history_line(line: str) -> str:
    # Candidate ids are only valid for one perception step. Keeping them in
    # history makes the model reuse stale ids such as cand_34 on later steps.
    line = re.sub(r"\bcand_(?:ground_)?\d+\b", "current-step-candidate", line)
    line = re.sub(r"\bcandidate_id[=:]\s*current-step-candidate\b", "candidate_id=current-step-candidate", line)
    return line
