"""History condenser: head + middle-summary + tail.

Replaces the previous `history[-10:]` hard truncation. Keeps the task plan
and earliest feedback (head), summarizes the middle into a single line, and
preserves recent context (tail). Heuristic only — no LLM call.

Why head matters: history[0] holds the [TASK PLAN] and history[1..2] hold
the first concrete actions ("opened WeChat at step 1"). Hard truncating
loses these by step 12, leaving the model to re-explore.

Why tail matters: recent feedback contains the immediate "screen changed",
"typed text appears" signals the model needs for next decisions.

Why middle gets compressed: 5-15 step-old action lines become repetitive
and crowd out tail. A 1-line summary preserves enough signal.
"""
from __future__ import annotations

from collections import Counter
from typing import Any


# Action prefixes recognised in history lines (must match summarize_for_history).
_ACTION_PREFIXES = {
    "click",
    "double_click",
    "right_click",
    "type",
    "key",
    "hotkey",
    "scroll",
    "wait",
}


def condense_history(
    history: list[str],
    *,
    keep_first: int = 3,
    keep_last: int = 7,
    max_size: int = 15,
) -> list[str]:
    """Compress history when it grows past max_size.

    Returns a new list. Does not mutate the input.
    """
    if len(history) <= max_size:
        return list(history)

    head = history[:keep_first]
    tail = history[-keep_last:] if keep_last > 0 else []
    middle_end = len(history) - keep_last if keep_last > 0 else len(history)
    middle = history[keep_first:middle_end]

    if not middle:
        return list(history)

    summary = _heuristic_summarize(middle)
    return list(head) + [f"[condensed {len(middle)} earlier steps: {summary}]"] + list(tail)


def _heuristic_summarize(middle: list[str]) -> str:
    """Extract distinct action types + last 2 unique feedback notes."""
    action_counts: Counter[str] = Counter()
    feedbacks: list[str] = []

    for line in middle:
        if not line:
            continue
        # Annotation / feedback line starts with `(` or `[`
        if line.startswith("(") or line.startswith("["):
            short = line[:80]
            feedbacks.append(short)
            continue
        first = line.split(" ", 1)[0]
        if first in _ACTION_PREFIXES:
            action_counts[first] += 1

    parts: list[str] = []
    if action_counts:
        action_str = ", ".join(f"{c}×{a}" for a, c in action_counts.most_common(5))
        parts.append(f"actions=[{action_str}]")

    if feedbacks:
        # Last 2 unique notes (newest first), then re-reverse to chronological
        seen: set[str] = set()
        recent: list[str] = []
        for f in reversed(feedbacks):
            if f not in seen:
                seen.add(f)
                recent.append(f)
            if len(recent) >= 2:
                break
        if recent:
            parts.append(f"recent_notes=[{' | '.join(reversed(recent))}]")

    return "; ".join(parts) or f"{len(middle)} intermediate observations"
