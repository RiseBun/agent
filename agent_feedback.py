from __future__ import annotations

import base64
import io
import math
import os
import re
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageChops, ImageStat

from agent_policy import POINTER_ACTIONS, candidate_label, short_text


SCREEN_CHANGE_THRESHOLD = float(os.getenv("SCREEN_CHANGE_THRESHOLD", "0.01"))
ALL_MODEL_ACTIONS = POINTER_ACTIONS | {"type", "key", "hotkey", "scroll", "wait", "done", "fail"}


@dataclass(frozen=True)
class ExecutionResult:
    action_summary: str
    history_summary: str
    action_type: str
    changed: bool
    diff_ratio: float
    text_evidence: str = ""
    feedback: str = ""
    history_feedback: str = ""
    state: str = ""

    @property
    def typed_text_visible(self) -> bool:
        return bool(self.text_evidence)

    @property
    def type_failed(self) -> bool:
        return self.action_type == "type" and not self.changed and not self.text_evidence


def summarize(action: dict[str, Any]) -> str:
    action_type = action.get("type", "?")
    reason = action.get("reason", "")
    suffix = f" -- {reason}" if reason else ""

    if action_type in POINTER_ACTIONS:
        label = action.get("candidate") or action.get("candidate_id") or action.get("element") or action.get("element_id") or "unknown candidate"
        if "x" in action and "y" in action:
            return f"{action_type} {label} ({action['x']},{action['y']}){suffix}"
        return f"{action_type} {label}{suffix}"
    if action_type == "type":
        text = action.get("text", "")
        return f'type "{short_text(text, 80)}"{suffix}'
    if action_type == "key":
        return f"key {action.get('key')}{suffix}"
    if action_type == "hotkey":
        return f"hotkey {'+'.join(action.get('keys', []))}{suffix}"
    if action_type == "scroll":
        return f"scroll {action.get('direction')} {action.get('amount', 3)}{suffix}"
    if action_type == "wait":
        return f"wait {action.get('seconds', 0.5)}s{suffix}"
    return f"{action_type}{suffix}"


def summarize_for_history(action: dict[str, Any]) -> str:
    action_type = action.get("type", "?")
    reason = action.get("reason", "")
    suffix = f" -- {reason}" if reason else ""

    if action_type in POINTER_ACTIONS:
        label = action.get("candidate") or action.get("element") or stable_action_target(action) or "pointer target"
        if "x" in action and "y" in action:
            return f"{action_type} {label}{suffix}"
        return f"{action_type} {label}{suffix}"
    if action_type == "type":
        text = action.get("text", "")
        return f'type "{short_text(text, 80)}"{suffix}'
    if action_type == "key":
        return f"key {action.get('key')}{suffix}"
    if action_type == "hotkey":
        return f"hotkey {'+'.join(action.get('keys', []))}{suffix}"
    if action_type == "scroll":
        return f"scroll {action.get('direction')} {action.get('amount', 3)}{suffix}"
    if action_type == "wait":
        return f"wait {action.get('seconds', 0.5)}s{suffix}"
    return f"{action_type}{suffix}"


def stable_action_target(action: dict[str, Any]) -> str:
    value = str(action.get("candidate_id") or action.get("element_id") or "")
    if re.fullmatch(r"cand_\d+", value):
        return ""
    return value


def screen_diff_ratio(before_b64: str, after_b64: str) -> float:
    before = _small_grayscale(before_b64)
    after = _small_grayscale(after_b64)
    if before.size != after.size:
        after = after.resize(before.size)
    diff = ImageChops.difference(before, after)
    stat = ImageStat.Stat(diff)
    return float(stat.mean[0] / 255.0)


def _small_grayscale(image_b64: str) -> Image.Image:
    raw = base64.b64decode(image_b64)
    image = Image.open(io.BytesIO(raw)).convert("L")
    width = 96
    height = max(1, int(image.height * (width / image.width)))
    return image.resize((width, height))


def feedback_line(summary: str, diff_ratio: float, action: dict[str, Any], *, text_evidence: str = "") -> str:
    changed = diff_ratio >= SCREEN_CHANGE_THRESHOLD
    action_type = action.get("type")
    if action_type == "type":
        if text_evidence:
            state = "screen changed and typed text appears in CANDIDATES" if changed else "typed text appears in CANDIDATES"
        elif changed:
            state = "screen changed but typed text not in CANDIDATES; verify it landed in the intended field"
        else:
            state = "type failed: screen unchanged and typed text not in CANDIDATES; locate the input field before retrying"
    elif action_type in POINTER_ACTIONS:
        if changed:
            state = "screen changed"
        else:
            # Tell model explicitly what to try next based on attempt count.
            # 3+ no-op clicks usually mean the candidate_id is wrong or
            # the element is unresponsive (e.g., OCR single character).
            state = "screen did not visibly change after click; if this was a single character from a multi-character name, use keyboard search (Ctrl+F) or pick a candidate that represents the full name"
    elif changed:
        state = "screen changed"
    elif action_type in {"key", "hotkey"}:
        state = "screen diff is tiny; this does not prove the input failed"
    else:
        state = "screen did not visibly change"
    return f"(feedback: after {summary}, {state}; diff={diff_ratio:.4f})"


def build_execution_result(
    action: dict[str, Any],
    *,
    diff_ratio: float,
    text_evidence: str = "",
    state: str = "",
) -> ExecutionResult:
    summary = summarize(action)
    history_summary = summarize_for_history(action)
    feedback = feedback_line(summary, diff_ratio, action, text_evidence=text_evidence)
    history_feedback = feedback_line(history_summary, diff_ratio, action, text_evidence=text_evidence)
    return ExecutionResult(
        action_summary=summary,
        history_summary=history_summary,
        action_type=str(action.get("type") or ""),
        changed=diff_ratio >= SCREEN_CHANGE_THRESHOLD,
        diff_ratio=diff_ratio,
        text_evidence=text_evidence,
        feedback=feedback,
        history_feedback=history_feedback,
        state=state,
    )


def wait_after_action(action: dict[str, Any]) -> float:
    action_type = action.get("type")
    if action_type == "wait":
        return float(action.get("seconds", 0.5))
    if action_type in POINTER_ACTIONS:
        return 0.8
    if action_type in {"type", "key", "hotkey"}:
        return 0.5
    if action_type == "scroll":
        return 0.4
    return 0.4


def has_taken_real_action(history: list[str]) -> bool:
    return any(
        line.startswith(("click ", "double_click ", "right_click ", "type ", "key ", "hotkey ", "scroll "))
        for line in history
    )


def has_recent_wait_loop(history: list[str]) -> bool:
    summaries = _recent_action_summaries(history, 4)
    return len(summaries) >= 2 and all(line.startswith("wait ") for line in summaries[-2:])


def has_recent_action_loop(history: list[str]) -> bool:
    summaries = _recent_action_summaries(history, 5)
    if len(summaries) < 3:
        return False
    normalized = [_normalize_summary(line) for line in summaries[-3:]]
    return normalized[0] == normalized[1] == normalized[2]


def is_unproductive_wait(action: dict[str, Any], history: list[str]) -> bool:
    return action.get("type") == "wait" and not has_taken_real_action(history)


def _recent_action_summaries(history: list[str], count: int) -> list[str]:
    actions = [
        line
        for line in history
        if not line.startswith("(") and line.split(" ", 1)[0] in ALL_MODEL_ACTIONS
    ]
    return actions[-count:]


def _normalize_summary(line: str) -> str:
    return re.sub(r"\s+--.*$", "", line).strip()


def action_fingerprint(action: dict[str, Any], candidates: list[dict[str, Any]] | None = None) -> str | None:
    action_type = action.get("type")
    if action_type == "type":
        text = short_text(action.get("text", ""), 120)
        return f"type:{text}" if text else None

    if action_type not in POINTER_ACTIONS:
        return None

    candidate = None
    candidate_id = action.get("candidate_id") or action.get("element_id")
    if candidates and candidate_id:
        candidate = next((item for item in candidates if item.get("id") == candidate_id), None)

    if candidate is not None:
        label = candidate_label(candidate)
        bbox = candidate.get("bbox", {})
        fallback = f"{candidate.get('role', '?')}@{bbox.get('x1')},{bbox.get('y1')},{bbox.get('x2')},{bbox.get('y2')}"
        return f"{action_type}:{label or fallback}"

    if action.get("candidate"):
        return f"{action_type}:{action['candidate']}"
    if candidate_id:
        return f"{action_type}:{candidate_id}"
    if "x" in action and "y" in action:
        return f"{action_type}@{action['x']},{action['y']}"
    return None


def is_blocked_action(
    action: dict[str, Any],
    candidates: list[dict[str, Any]],
    blocked_actions: set[str],
    *,
    text_evidence,
) -> str | None:
    fingerprint = action_fingerprint(action, candidates)
    if not fingerprint or fingerprint not in blocked_actions:
        return None
    if action.get("type") == "type" and not text_evidence(action.get("text", ""), candidates):
        return None
    return fingerprint


def should_block_after_execution(action: dict[str, Any]) -> bool:
    return action.get("type") in POINTER_ACTIONS


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
