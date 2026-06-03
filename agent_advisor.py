"""Pre-execution advisor: catches reason/action decoupling.

Before executing a pointer action, ask the VLM (with annotated screenshot)
to verify the chosen candidate actually advances the task. Catches the
classic failure mode: model writes "I'm clicking 文件传输助手 (cand_159)"
but cand_159 is actually XNova in the contact list.

Cost: 1 extra VLM call per RISKY pointer step. Gated by `should_advise()`
so most steps still take 1 VLM call, not 2. Set ADVISOR_ENABLED=0 to disable.

Failure mode: advisor fails open (verdict=confirm) on parse/network errors so
the agent never gets stuck because of advisor unavailability.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from agent_intent import TaskIntent
from agent_observation import sanitize_history
from agent_policy import candidate_label
from agent_trace import current as _current_tracer


ADVISOR_ENABLED = os.getenv("ADVISOR_ENABLED", "1") != "0"


ADVISOR_SYSTEM_PROMPT = """You are a sanity-checker for a desktop GUI agent.

The agent has proposed an action. Your job is to verify it will advance the user's task. The screenshot has candidate IDs drawn as colored boxes (blue=UIA, green=OCR, orange=OmniParser).

Output a strict JSON object, no prose, no markdown:
{"verdict": "confirm" | "refute", "reason": "<one sentence>"}

REFUTE when:
- Chosen candidate text does NOT represent the task target (e.g. clicking single char "文" when target is multi-char name "文件传输助手"; clicking "XNova" when target is "文件传输助手")
- Wrong scope: clicking a desktop / other-app window when the requested app is already foreground
- The action contradicts the task plan (e.g. clicking inside chat history area when the model should be typing in the input field)
- The candidate is clearly stale (e.g. a "Send" button that's already been pressed and is now disabled)

CONFIRM when:
- Candidate clearly matches the target by text or visual position in the screenshot
- Action follows the plan / advances toward the goal
- Keyboard fallbacks (Win key, Ctrl+F, typing) are reasonable for the situation
- The match is plausible even if not pixel-perfect

Be strict on text-mismatch cases. Be lenient on plausible-but-imperfect matches.
"""


def _candidate_for_action(
    action: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    cid = action.get("candidate_id") or action.get("element_id")
    if not cid:
        return None
    return next((c for c in candidates if c.get("id") == cid), None)


def should_advise(
    action: dict[str, Any],
    candidates: list[dict[str, Any]],
    intent: TaskIntent,
    history: list[str],
) -> tuple[bool, str]:
    """Decide whether to invoke advisor. Returns (should_advise, gate_reason).

    Gate philosophy: advisor catches reason/action decoupling. The high-value
    cases are:
      1. OCR candidates with short text (single chars are the worst offender)
      2. OCR text that doesn't overlap a known recipient
      3. text-role candidates (usually inside chat history, not the contact)
      4. Any pointer action when recent history shows rejection — signals the
         model is fishing.
    """
    if not ADVISOR_ENABLED:
        return False, "advisor disabled"

    a_type = action.get("type")
    if a_type not in {"click", "double_click", "right_click"}:
        return False, "non-pointer action"

    cand = _candidate_for_action(action, candidates)
    if cand is None:
        return False, "no candidate"

    # OCR with short text (single CJK / 1-3 letters) — top failure mode
    if cand.get("source") == "ocr":
        text = str(cand.get("text") or "").strip()
        if len(text) < 4:
            return True, f"OCR text short ({len(text)} chars: {text!r})"
        # OCR + message intent: verify text overlaps recipient
        if intent.message:
            recipient = intent.message[0]
            if recipient and recipient not in text and text not in recipient:
                return True, f"OCR text {text!r} doesn't overlap recipient {recipient!r}"

    # text-role candidate (often inside chat history, easy to misclick)
    if cand.get("role") == "text":
        return True, "text-role candidate"

    # Recent rejection / refutation in history — model is fishing
    recent = " ".join(history[-3:]) if history else ""
    if any(
        marker in recent
        for marker in (
            "blocked candidate",
            "blocked repeated",
            "invalid element",
            "advisor refuted",
        )
    ):
        return True, "recent rejection in history"

    return False, "low risk"


def advise(
    task: str,
    image_b64: str,
    fmt: str,
    intent: TaskIntent,
    action: dict[str, Any],
    candidate: dict[str, Any] | None,
    history: list[str],
    planning_candidates: list[dict[str, Any]],
    *,
    client,
    model: str,
) -> dict[str, Any]:
    """Ask VLM to verify the action. Returns {"verdict", "reason"}.

    Fail-open: any error returns confirm so the advisor never blocks the agent
    permanently. The error is recorded in the trace.
    """
    # Re-annotate the image so the advisor sees candidate IDs (same as think())
    try:
        from agent_vlm import annotate_candidates_for_vlm, _ANNOTATION_ENABLED
        if _ANNOTATION_ENABLED and planning_candidates:
            display_image = annotate_candidates_for_vlm(image_b64, planning_candidates)
        else:
            display_image = image_b64
    except Exception:
        display_image = image_b64

    cand_label = candidate_label(candidate) if candidate else action.get("candidate_id", "?")
    safe_history = sanitize_history(history[-6:])
    history_text = "\n".join(f"- {line}" for line in safe_history) or "(none)"

    intent_lines: list[str] = []
    if intent.requested_app:
        intent_lines.append(f"app={intent.requested_app}")
    if intent.message:
        recipient, msg = intent.message
        intent_lines.append(f"recipient={recipient!r}")
        intent_lines.append(f"message={msg!r}")
    if intent.plan:
        plan_str = " > ".join(intent.plan)
        intent_lines.append(f"plan=[{plan_str}]")
    intent_text = "; ".join(intent_lines) or "no structured intent"

    user_text = (
        f"User task: {task}\n"
        f"Intent: {intent_text}\n\n"
        f"Agent's proposed action:\n{json.dumps(action, ensure_ascii=False, indent=2)}\n"
        f"Target candidate label: {cand_label}\n\n"
        f"Recent history:\n{history_text}\n\n"
        "Will this action advance the task? Verify against the screenshot. "
        "Output strict JSON only."
    )

    mime = "image/jpeg" if fmt == "jpeg" else "image/png"
    tracer = _current_tracer()
    tracer.event("advisor_request", {
        "model": model,
        "action": action,
        "candidate_label": cand_label,
        "user_text": user_text,
    })

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": ADVISOR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{display_image}"}},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
            temperature=0.0,
        )
    except Exception as exc:
        tracer.event("advisor_error", {"error": str(exc)})
        return {"verdict": "confirm", "reason": f"advisor unavailable: {exc}"}

    raw = response.choices[0].message.content or ""
    verdict = _parse_advisor_response(raw)
    tracer.event("advisor_response", {"raw": raw, "verdict": verdict})
    return verdict


def _parse_advisor_response(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {"verdict": "confirm", "reason": "advisor reply not parseable"}
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"verdict": "confirm", "reason": "advisor JSON malformed"}
    if not isinstance(obj, dict):
        return {"verdict": "confirm", "reason": "advisor reply not a JSON object"}
    verdict = obj.get("verdict", "confirm")
    if verdict not in {"confirm", "refute"}:
        verdict = "confirm"
    reason = str(obj.get("reason", ""))[:200]
    return {"verdict": verdict, "reason": reason}
