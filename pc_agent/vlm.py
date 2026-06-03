"""VLM client: prompt, action parsing, and the think() planning step."""
from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFont

from .actions import validate_model_action
from .intent import (
    TaskIntent,
    format_task_intent_block,
)
from .observation import (
    format_candidates,
    sanitize_history,
    ui_state_summary,
)
from .policy import PlanningView, candidate_label, short_text
from .trace import current as _current_tracer


load_dotenv()

API_KEY = os.getenv("DASHSCOPE_API_KEY")
MODEL = os.getenv("VLM_MODEL", "qwen-vl-max-latest")
BASE_URL = os.getenv("VLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

_client: OpenAI | None = None

_ANNOTATION_ENABLED = os.getenv("ANNOTATED_SCREENSHOT", "1") != "0"


def annotate_candidates_for_vlm(image_b64: str, candidates: list[dict[str, Any]]) -> str:
    """Overlay candidate IDs on screenshot for direct visual grounding.

    Instead of requiring the VLM to mentally map cand_X text descriptions back to
    screenshot locations, we draw labeled boxes so it can visually select.
    """
    try:
        image = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
    except Exception:
        return image_b64  # Fallback to raw image

    draw = ImageDraw.Draw(image)
    font = _load_annot_font()

    for item in candidates:
        bbox = item.get("bbox") or {}
        try:
            x1 = int(bbox["x1"])
            y1 = int(bbox["y1"])
            x2 = int(bbox["x2"])
            y2 = int(bbox["y2"])
        except (KeyError, TypeError, ValueError):
            continue

        cand_id = item.get("id", "")
        if not cand_id:
            continue

        # Color by source
        color = _candidate_annot_color(item)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)

        # Label: id + truncated text
        label = f"{cand_id}"
        text_short = item.get("text") or item.get("role") or ""
        if text_short:
            label = f"{cand_id} {short_text(text_short, 30)}"
        label = label[:40]

        text_bbox = draw.textbbox((x1, y1), label, font=font)
        label_h = text_bbox[3] - text_bbox[1] + 4
        label_w = text_bbox[2] - text_bbox[0] + 6

        # Place label inside bbox if space, else above
        if y2 - y1 >= label_h + 6 and x2 - x1 >= label_w + 6:
            top = y1 + 3
        else:
            top = max(0, y1 - label_h - 2)
        draw.rectangle((x1, top, x1 + label_w, top + label_h), fill=color)
        draw.text((x1 + 3, top + 2), label, fill=(0, 0, 0), font=font)

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _candidate_annot_color(item: dict[str, Any]) -> tuple[int, int, int]:
    source = item.get("source")
    if source == "uia":
        return (0, 150, 255)   # Blue
    if source == "ocr":
        return (50, 210, 80)    # Green
    if source == "omniparser":
        return (255, 160, 20)  # Orange
    return (200, 100, 255)     # Purple


def _load_annot_font() -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", 12)
    except Exception:
        return ImageFont.load_default()


SYSTEM_PROMPT = """You are a desktop automation agent for a Windows PC.

Each turn you receive:
- a screenshot for visual context
- TASK_INTENT: structured fields parsed from the user's task
- UI_STATE_SUMMARY: foreground / open windows / input candidates
- CANDIDATES: fused interactable elements from UI Automation, OCR, and visual parsers
- recent feedback and history

Return exactly one strict JSON object. No prose, no markdown.

Action schema:
- {"type":"click","candidate_id":"cand_3","reason":"..."}
- {"type":"double_click","candidate_id":"cand_3","reason":"..."}
- {"type":"right_click","candidate_id":"cand_3","reason":"..."}
- {"type":"drag","from_candidate_id":"cand_3","to_candidate_id":"cand_5","reason":"..."}
- {"type":"type","text":"...","reason":"..."}
- {"type":"key","key":"enter","reason":"..."}
- {"type":"hotkey","keys":["ctrl","l"],"reason":"..."}
- {"type":"hold_key","key":"shift","seconds":1.5,"reason":"..."}
- {"type":"scroll","direction":"down","amount":3,"reason":"..."}
- {"type":"wait","seconds":1.0,"reason":"..."}
- {"type":"ground","target":"visible target description","pointer_type":"click","reason":"..."}
- {"type":"done","reason":"..."}
- {"type":"fail","reason":"..."}

DECISION PROCEDURE — apply in order, stop at the first match:

P1. TASK_COMPLETE — If the screenshot or CANDIDATES already show the task accomplished, return done.

P2. EXPLICIT_ACTION — If TASK_INTENT.explicit_action is non-null, emit that action verbatim. Do not substitute a click even if a labeled candidate seems to match — the user named the action.

P3. OPEN_REQUESTED_APP — If TASK_INTENT.requested_app is set and that app is NOT the foreground process, in this order:
  (a) a taskbar button candidate matching the app
  (b) a desktop shortcut / pinned icon candidate matching the app
  (c) Win key, then type the app name in search
Never use Chrome/Edge/browser/address-bar candidates as fallback unless TASK_INTENT.has_web_intent is true.
If a previous click on (a) did not change the foreground process (state evidence still shows the old foreground), a Win11 multi-window taskbar button opened a thumbnail strip — do NOT retry (a); jump to (c) Win+search, or use Alt+Tab.

P4. IN_APP_NAVIGATION — If the requested app is foreground (or no app named), prefer keyboard paths (Ctrl+F / Ctrl+K / arrows / Tab) over hunting for icons. For TASK_INTENT.message non-null: in-app search → type recipient → open chat → type message → send.

P5. VISIBLE_CANDIDATE — If a CANDIDATE matches the task target by text/role, emit click / double_click / right_click using its candidate_id.

P6. ACTIVE_GROUNDING — Target visible in screenshot but absent from CANDIDATES → return ground with a concise target description. Do not invent ids or click unrelated candidates.

P7. KEYBOARD_FALLBACK — If the target is not directly visible but the workflow has a reliable keyboard path, use keyboard navigation.

P8. FAIL — Otherwise return fail with a brief reason.

CONSTRAINTS — always true:
C1. JSON strict: double-quoted keys/strings, no comments, no trailing commas.
C2. Pointer actions use candidate_id only; never output raw x/y.
C3. No "move" action.
C4. Never click the foreground root WindowControl just to focus it; advance with a child element, keyboard, or fail.
C5. Trust the feedback line over raw screen diff. For `type`, the feedback states explicitly whether the typed text appears in CANDIDATES afterward; "type failed" is a hard failure that requires locating the input before retrying.
C6. Repeating an identical type or click usually duplicates effects; only repeat when the current screen clearly lacks the prior result.
C7. Treat PowerShell text as stale logs unless the task explicitly targets PowerShell.
C8. "wait" only sleeps; it does not open apps, type, or click.
C9. Type-first when state is already right: When TASK_INTENT.message is set, the requested app is the foreground process, AND the screenshot shows the recipient's chat already open (their name in the chat header, input area visible), the next action MUST be {"type":"type","text":<message>} — do NOT pre-click any candidate to "focus" the input. Chat apps auto-focus the input on chat selection; a defensive click (especially on an OCR text candidate inside the chat history) can deselect the input and break state. Only if the typed text fails to appear in CANDIDATES afterward, THEN locate the input and retry.
C10. Recipient match: When TASK_INTENT.message.recipient is set, you MUST pick a candidate whose text represents the FULL recipient name (e.g., "文件传输助手"), not a single character from it. If no full-name candidate exists, use keyboard search (Ctrl+F) to find the contact — clicking individual characters ("文", "传") will not work. When in doubt, use Ctrl+F.
C11. Plan progress: When TASK_INTENT.plan is present, state which plan step you are on in the 'reason' field using the format "[step N of M] <action>; status of prior steps: <done/pending>". Example: "[step 2 of 4] click 文件传输助手 to open chat; status: 1=open WeChat (done), 3=type message (pending), 4=send (pending)". This makes your progress visible to yourself and reduces getting lost mid-task.
C12. Success criteria are externally verified: TASK_INTENT.success_criteria lists deterministic checks the agent harness runs BEFORE accepting your `done`. If any criterion fails, your `done` is rejected with feedback and you MUST continue. For message tasks: "text appears in CANDIDATES" alone is NOT enough — the text must appear OUTSIDE the input field (i.e., in chat history after Send was pressed and the input cleared). Do not emit `done` until you have visual evidence the message was sent.
C13. ground is a perception request, not an executor action. Use it only when the target is visible but missing from CANDIDATES; never include x/y or candidate_id in ground.
"""


def get_client() -> OpenAI:
    global _client
    if not API_KEY:
        raise RuntimeError("DASHSCOPE_API_KEY is required for action planning. Dump mode does not need it.")
    if _client is None:
        _client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    return _client


def think(
    task: str,
    image_b64: str,
    fmt: str,
    width: int,
    height: int,
    candidates: list[dict[str, Any]],
    history: list[str],
    blocked_actions: set[str],
    intent: TaskIntent,
    planning_candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    safe_history = sanitize_history(history)
    history_text = "\n".join(f"{i + 1}. {line}" for i, line in enumerate(safe_history)) or "(no actions yet)"
    blocked_text = "\n".join(f"- {line}" for line in sorted(blocked_actions)) or "(none)"
    state_text = ui_state_summary(candidates) or "(no compact UI state available)"
    intent_block = format_task_intent_block(intent)
    # Use annotated screenshot if enabled (candidates shown on screen with IDs)
    if _ANNOTATION_ENABLED and planning_candidates:
        display_image = annotate_candidates_for_vlm(image_b64, planning_candidates)
        annot_note = " (the first image is the raw screenshot; the second image has candidate IDs drawn in colored boxes: blue=UIA, green=OCR, orange=OmniParser)"
    else:
        display_image = image_b64
        annot_note = ""
    user_text = (
        f"Task: {task}\n"
        f"Screen resolution: {width}x{height}\n\n"
        f"{intent_block}\n\n"
        f"UI_STATE_SUMMARY:\n{state_text}\n\n"
        f"CANDIDATES:\n{format_candidates(planning_candidates)}\n\n"
        f"Blocked repeated actions:\n{blocked_text}\n\n"
        f"Recent feedback/actions, oldest first:\n{history_text}\n\n"
        f"Apply the DECISION PROCEDURE in order. Pointer actions must use candidate_id.{annot_note}"
    )
    mime = "image/jpeg" if fmt == "jpeg" else "image/png"
    image_blocks = [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
    ]
    if display_image != image_b64:
        image_blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{display_image}"}})
    tracer = _current_tracer()
    tracer.event("vlm_request", {
        "model": MODEL,
        "planning_candidates": len(planning_candidates),
        "history_lines": len(safe_history),
        "blocked": sorted(blocked_actions),
        "annotated_screenshot": display_image != image_b64,
        "image_variants": ["raw", "annotated"] if display_image != image_b64 else ["raw"],
        "user_text": user_text,
        "system_prompt": SYSTEM_PROMPT,
    })
    response = get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [*image_blocks, {"type": "text", "text": user_text}],
            },
        ],
        temperature=0.0,
    )
    raw = response.choices[0].message.content or ""
    try:
        action = parse_action(raw)
    except Exception as exc:
        tracer.event("vlm_response", {"raw": raw, "parse_error": str(exc)})
        raise
    tracer.event("vlm_response", {"raw": raw, "action": action})
    return action


def parse_action(text: str | None) -> dict[str, Any]:
    return validate_model_action(parse_json_object(text or ""))


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object in model reply: {text[:200]}")
    json_text = match.group(0)
    try:
        obj = json.loads(json_text)
    except json.JSONDecodeError:
        repaired = repair_json_object(json_text)
        try:
            obj = json.loads(repaired)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON from model: {exc}. Raw reply: {text[:500]}") from exc
    if not isinstance(obj, dict):
        raise ValueError("model JSON reply must be an object")
    return obj


def repair_json_object(text: str) -> str:
    text = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:", r'\1"\2":', text)
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text


def is_fatal_vlm_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return (
        "error code: 401" in text
        or "error code: 403" in text
        or "access_denied" in text
        or "invalid api key" in text
        or "permission" in text
    )


# Re-export for callers that previously imported from cloud
__all__ = [
    "SYSTEM_PROMPT",
    "MODEL",
    "BASE_URL",
    "get_client",
    "think",
    "parse_action",
    "parse_json_object",
    "repair_json_object",
    "is_fatal_vlm_error",
    "PlanningView",
]
