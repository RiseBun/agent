from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from .actions import POINTER_ACTIONS
from .intent import (
    app_is_browser,
    has_web_intent,
    infer_message_intent,
    infer_requested_app_name,
)


UIA_OPAQUE_PROCESSES = {
    "wechat.exe",
    "weixin.exe",
    "feishu.exe",
    "lark.exe",
    "qq.exe",
    "tim.exe",
    "dingtalk.exe",
    "discord.exe",
    "slack.exe",
    "telegram.exe",
}

REQUESTED_APP_PROCESSES: dict[str, set[str]] = {
    "微信": {"wechat.exe", "weixin.exe"},
    "weixin": {"wechat.exe", "weixin.exe"},
    "wechat": {"wechat.exe", "weixin.exe"},
    "飞书": {"feishu.exe", "lark.exe"},
    "feishu": {"feishu.exe", "lark.exe"},
    "lark": {"feishu.exe", "lark.exe"},
    "qq": {"qq.exe", "tim.exe"},
    "钉钉": {"dingtalk.exe"},
    "dingtalk": {"dingtalk.exe"},
    "记事本": {"notepad.exe"},
    "notepad": {"notepad.exe"},
    "chrome": {"chrome.exe"},
    "edge": {"msedge.exe"},
    "powershell": {"powershell.exe", "pwsh.exe"},
    "vscode": {"code.exe"},
}

OMNIPARSER_POLICY = os.getenv("OMNIPARSER_POLICY", "auto").strip().lower()
OCR_POLICY = os.getenv("OCR_POLICY", "auto").strip().lower()


def foreground_app_is_uia_opaque(foreground_info: dict[str, Any] | None) -> bool:
    if not foreground_info or not foreground_info.get("available"):
        return False
    process = str(foreground_info.get("process_name") or "").lower()
    return process in UIA_OPAQUE_PROCESSES


@dataclass(frozen=True)
class PlanningView:
    """Result of planning-time candidate filtering.

    visible:  candidates the LLM may target.
    rejected: candidate_id -> reason. Each reason already embeds the
              follow-up guidance, so callers can surface it verbatim.
    """

    visible: list[dict[str, Any]] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)


def build_planning_view(
    task: str,
    candidates: list[dict[str, Any]],
    history: list[str] | None = None,
    foreground_info: dict[str, Any] | None = None,
) -> PlanningView:
    target_app_foreground = requested_app_is_foreground(task, candidates, history, foreground_info)
    visible: list[dict[str, Any]] = []
    rejected: dict[str, str] = {}
    for item in candidates:
        reason = planning_candidate_rejection_reason(
            task, item, candidates, target_app_foreground=target_app_foreground
        )
        if reason is None:
            visible.append(item)
            continue
        cid = item.get("id")
        if isinstance(cid, str) and cid:
            rejected[cid] = reason
    return PlanningView(visible=visible, rejected=rejected)


def candidates_for_planning(
    task: str,
    candidates: list[dict[str, Any]],
    history: list[str] | None = None,
    foreground_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    return build_planning_view(task, candidates, history, foreground_info).visible


def pointer_outside_planning_reason(
    action: dict[str, Any],
    view: PlanningView,
    all_candidates: list[dict[str, Any]],
) -> str | None:
    """Single gate for pointer actions.

    Returns None when the candidate_id is in the planning view's visible list.
    Otherwise returns the most specific reason available: the one recorded at
    planning time, or a generic 'not in CANDIDATES' message when the model
    hallucinated an id.
    """
    if action.get("type") not in POINTER_ACTIONS:
        return None
    candidate_id = action.get("candidate_id") or action.get("element_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        return None
    if any(item.get("id") == candidate_id for item in view.visible):
        return None
    if candidate_id in view.rejected:
        return view.rejected[candidate_id]
    hidden = next((item for item in all_candidates if item.get("id") == candidate_id), None)
    if hidden is not None:
        return (
            f"{candidate_id} ({candidate_label(hidden)}) was filtered out for this step; "
            "use only ids shown in CANDIDATES, request ground for a visible missing target, or fall back to keyboard search/hotkeys."
        )
    return (
        f"{candidate_id} is not in CANDIDATES; do not invent ids. "
        "Use a visible id, request ground for a visible missing target, or fall back to keyboard search/hotkeys."
    )


def planning_candidate_rejection_reason(
    task: str,
    candidate: dict[str, Any],
    candidates: list[dict[str, Any]] | None = None,
    *,
    target_app_foreground: bool | None = None,
) -> str | None:
    """Reason a candidate is unsuitable for planning, or None if it should be planned.

    Each non-None reason already embeds the follow-up guidance, so callers
    can surface it verbatim without adding a per-category hint.
    """
    if not candidate.get("enabled", True):
        return "candidate is disabled"
    role = candidate.get("role")
    if role == "container":
        return "container candidates are not direct task targets"
    scope = candidate_scope(candidate)
    if target_app_foreground is None:
        target_app_foreground = requested_app_is_foreground(task, candidates or [])
    if target_app_foreground and scope in {"desktop", "taskbar"}:
        return (
            f"{candidate_label(candidate)} is outside the requested foreground app; "
            "stay inside the app and use keyboard search/hotkeys when in-app candidates are sparse"
        )
    if target_app_foreground and role == "window":
        return (
            "root app window is not a precise in-app target; "
            "use a child element, in-app search, or a keyboard shortcut"
        )
    if scope == "desktop" and role != "window" and not is_desktop_shortcut_candidate(candidate):
        return (
            f"{candidate_label(candidate)} belongs to another desktop window subtree; "
            "use Start/Search or a matching app candidate instead"
        )
    if role == "window":
        if scope == "foreground":
            return (
                "foreground root window is already focused; clicking it does not advance the task. "
                "Use a child element, in-app search, or a keyboard shortcut"
            )
        if scope == "desktop" and not candidate_matches_requested_app(task, candidate):
            return (
                f"{candidate_label(candidate)} is another open window, not the requested app; "
                "use Start/Search or a taskbar/desktop shortcut for the requested app"
            )
    if is_sparse_uia_candidate(candidate):
        return (
            f"{candidate_label(candidate)} has no name/text evidence; "
            "choose a named candidate, or use OCR/visual candidates or keyboard search"
        )
    if is_browser_detour_candidate(task, candidate):
        app_name = infer_requested_app_name(task) or "the requested app"
        return (
            f"{candidate_label(candidate)} is a browser detour for opening {app_name}; "
            "use Start/Search or a matching taskbar/desktop shortcut, not a browser"
        )
    if target_app_foreground:
        recipient_reject = recipient_match_rejection(task, candidate)
        if recipient_reject:
            return recipient_reject
    return None


def is_sparse_uia_candidate(candidate: dict[str, Any]) -> bool:
    if candidate.get("source") != "uia":
        return False
    if candidate.get("role") in {"input", "window", "text"}:
        return False
    if candidate_scope(candidate) == "taskbar":
        return False
    return not candidate_display_text(candidate)


def is_desktop_shortcut_candidate(candidate: dict[str, Any]) -> bool:
    if candidate.get("source") != "uia":
        return False
    raw_role = str(candidate.get("raw_role") or "")
    return candidate.get("role") in {"list_item", "app_icon"} or raw_role in {"ListItemControl"}


def candidate_matches_requested_app(task: str, candidate: dict[str, Any]) -> bool:
    app_name = infer_requested_app_name(task)
    if not app_name:
        return False
    return normalize_text_for_match(app_name) in candidate_text_blob(candidate)


def requested_app_is_foreground(
    task: str,
    candidates: list[dict[str, Any]],
    history: list[str] | None = None,
    foreground_info: dict[str, Any] | None = None,
) -> bool:
    app_name = infer_requested_app_name(task)
    if not app_name:
        return False
    if foreground_info and foreground_info.get("available"):
        process = str(foreground_info.get("process_name") or "").lower()
        if process:
            expected = REQUESTED_APP_PROCESSES.get(app_name) or REQUESTED_APP_PROCESSES.get(app_name.lower())
            if expected and process in expected:
                return True
            if app_name.isascii() and app_name.lower() in process:
                return True
    app_text = normalize_text_for_match(app_name)
    if any(
        item.get("role") == "window"
        and candidate_scope(item) == "foreground"
        and app_text in candidate_text_blob(item)
        for item in candidates
    ):
        return True
    if history:
        marker = f"foreground window: uia:window:{app_name}"
        return any(marker in line for line in history[-6:])
    return False


def is_browser_detour_candidate(task: str, candidate: dict[str, Any]) -> bool:
    app_name = infer_requested_app_name(task)
    if not app_name or app_is_browser(app_name) or has_web_intent(task):
        return False
    blob = candidate_text_blob(candidate)
    return any(
        keyword in blob
        for keyword in (
            "chrome",
            "googlechrome",
            "edge",
            "microsoftedge",
            "浏览器",
            "addressandsearchbar",
            "地址和搜索栏",
        )
    )


def recipient_match_rejection(task: str, candidate: dict[str, Any]) -> str | None:
    """Reject click candidates whose visible text shares no SUBSTANTIAL overlap with the
    TASK_INTENT message recipient. Catches:
    - Single character clicks ('文', '传') when the recipient is '文件传输助手'
    - Wrong names that coincidentally share one character (e.g., 'XNova' shares nothing)
    """
    message = infer_message_intent(task)
    if not message:
        return None
    recipient = message[0]
    if not recipient:
        return None
    if len(recipient) < 2:
        return None  # Single-char recipients allow any match
    role = candidate.get("role")
    if role not in {"list_item", "menu_item", "tab", "link", "text", "button"}:
        return None
    pieces: list[str] = []
    text = candidate.get("text") or ""
    if text:
        pieces.append(str(text))
    related = candidate.get("related_text")
    if isinstance(related, list):
        pieces.extend(str(item) for item in related if item)
    if not pieces:
        return None
    combined = " ".join(pieces)

    # Require substantial overlap: at least 2 consecutive chars from recipient,
    # or the full recipient (allowing one char偏差 for slight OCR errors)
    if _substantial_overlap(combined, recipient):
        return None  # Passes: has substantial match
    return (
        f"{candidate_label(candidate)} text does not substantially overlap recipient '{recipient}'; "
        "use keyboard search (Ctrl+F) to find the contact"
    )


def _substantial_overlap(candidate_text: str, recipient: str) -> bool:
    """Check if candidate has substantial overlap with recipient.

    Substantial = at least 2 consecutive chars, or full name (with tolerance for 1 char error).
    """
    if not candidate_text or not recipient:
        return False
    norm_cand = "".join(candidate_text.split())
    norm_recp = "".join(recipient.split())
    if not norm_cand or not norm_recp:
        return False

    # Exact match (with 1-char tolerance for OCR typos)
    if len(norm_recp) <= 3:
        if norm_cand == norm_recp:
            return True
    else:
        # Full name match allowing 1-char error
        if abs(len(norm_cand) - len(norm_recp)) <= 1 and norm_cand in norm_recp:
            return True
        if norm_recp in norm_cand:
            return True

    # Consecutive substring: need at least 2 chars
    if len(norm_cand) >= 2:
        for i in range(len(norm_cand) - 1):
            pair = norm_cand[i:i+2]
            if pair in norm_recp:
                return True

    # Single char is NOT substantial for multi-char recipients
    return False


def candidate_text_blob(candidate: dict[str, Any]) -> str:
    parts = [
        candidate.get("text", ""),
        candidate.get("role", ""),
        candidate.get("raw_role", ""),
    ]
    related = candidate.get("related_text")
    if isinstance(related, list):
        parts.extend(str(item) for item in related)
    raw = candidate.get("raw")
    if isinstance(raw, dict):
        parts.extend(str(raw.get(key, "")) for key in ("name", "role", "source"))
    return normalize_text_for_match(" ".join(str(part) for part in parts if part))


def candidate_display_text(candidate: dict[str, Any]) -> str:
    pieces: list[str] = []
    for key in ("text", "name"):
        value = candidate.get(key)
        if value:
            pieces.append(str(value))
    related = candidate.get("related_text")
    if isinstance(related, list):
        pieces.extend(str(item) for item in related if item)
    raw = candidate.get("raw")
    if isinstance(raw, dict):
        value = raw.get("name")
        if value:
            pieces.append(str(value))
    return " ".join(piece.strip() for piece in pieces if piece and piece.strip())


def should_use_visual_candidates(
    task: str,
    history: list[str],
    *,
    force_visual: bool = False,
    disable_visual: bool = False,
    opaque: bool = False,
) -> bool:
    if disable_visual:
        return False
    if force_visual:
        return True
    if OMNIPARSER_POLICY in {"always", "true", "1", "yes"}:
        return True
    if OMNIPARSER_POLICY in {"never", "false", "0", "no"}:
        return False
    if opaque:
        return True

    task_text = task.lower()
    visual_keywords = (
        "icon",
        "image",
        "visual",
        "canvas",
        "图标",
        "图片",
        "视觉",
        "按钮",
        "找",
        "定位",
        "框",
    )
    if any(keyword in task_text for keyword in visual_keywords):
        return True
    return any(
        marker in line
        for line in history[-6:]
        for marker in (
            "retry with visual candidates",
            "invalid hidden candidate",
            "blocked unnamed UIA click",
            "insufficient foreground candidates",
        )
    )


def can_retry_with_visual(include_visual: bool, force_visual: bool, disable_visual: bool) -> bool:
    if include_visual or force_visual or disable_visual:
        return False
    return OMNIPARSER_POLICY not in {"never", "false", "0", "no"}


def should_use_ocr_candidates(
    task: str,
    history: list[str],
    *,
    disable_ocr: bool = False,
    opaque: bool = False,
) -> bool:
    if disable_ocr:
        return False
    if OCR_POLICY in {"always", "true", "1", "yes"}:
        return True
    if OCR_POLICY in {"never", "false", "0", "no"}:
        return False
    if opaque:
        return True
    task_text = task.lower()
    ocr_keywords = ("找", "定位", "文字", "文本", "按钮", "发送", "收件箱", "草稿箱", "联系人", "message", "text")
    if any(keyword in task_text for keyword in ocr_keywords):
        return True
    return any(
        marker in line
        for line in history[-6:]
        for marker in (
            "retry with ocr candidates",
            "invalid hidden candidate",
            "blocked unnamed UIA click",
            "insufficient foreground candidates",
        )
    )


def can_retry_with_ocr(include_ocr: bool, disable_ocr: bool) -> bool:
    if include_ocr or disable_ocr:
        return False
    return OCR_POLICY not in {"never", "false", "0", "no"}


def candidate_scope(candidate: dict[str, Any]) -> str:
    scope = candidate.get("scope")
    if isinstance(scope, str) and scope:
        return scope
    raw = candidate.get("raw")
    if isinstance(raw, dict):
        source = raw.get("source")
        if isinstance(source, str) and source:
            return source
    return ""


def candidate_label(candidate: dict[str, Any]) -> str:
    text = short_text(candidate.get("text") or "", 80)
    role = candidate.get("role") or "unknown"
    source = candidate.get("source") or "unknown"
    return f"{source}:{role}:{text}" if text else f"{source}:{role}"


def short_text(text: Any, limit: int = 100) -> str:
    value = " ".join(str(text).split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)] + "..."


def normalize_text_for_match(text: Any) -> str:
    return "".join(str(text).lower().split())
