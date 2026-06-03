"""Post-action reflection: catches stuck-loops and off-track trajectories.

Distinct from agent_advisor (which validates a PROPOSED action before execution).
Reflection looks BACKWARD: every N steps, examines the trajectory + current
screen and emits one of {on_track, cycle_detected, task_complete, off_track}.

Following Agent-S REFLECTION_ON_TRAJECTORY pattern: reflection emits ONLY
meta-feedback, never specific actions, so it doesn't conflict with the main
think() decision path. Signal is injected into history; model reads it next
turn and adjusts strategy.

Cost: 1 extra VLM call every REFLECTION_INTERVAL (default 3) steps. Skipped
on single-action tasks (explicit_action) and when no plan exists.

Failure mode: parse/network errors return on_track + empty message — never
blocks the agent. ADVISOR_ENABLED=0 also disables this (shared kill-switch
for second-opinion mechanisms).
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from agent_intent import TaskIntent
from agent_observation import sanitize_history
from agent_trace import current as _current_tracer


REFLECTION_INTERVAL = int(os.getenv("REFLECTION_INTERVAL", "3"))
REFLECTION_ENABLED = os.getenv("REFLECTION_ENABLED", "1") != "0"


REFLECTION_SYSTEM_PROMPT = """You are a meta-reflection agent for a desktop GUI agent.

You see the agent's recent trajectory (actions + feedback) and the current screen.
Your job: emit one signal that describes the trajectory's health.

Output strict JSON only, no prose, no markdown:
{"kind": "<signal>", "message": "<one short sentence>"}

SIGNALS:
- "on_track": agent is making progress. (Default — pick this unless you have clear evidence otherwise.)
- "cycle_detected": agent is stuck. Symptoms: same action type repeated 3+ times without screen advance, many click attempts on similar candidates with no progress, same "screen did not change" feedback repeated. Message should suggest a STRATEGY SHIFT (e.g., "switch to keyboard search", "back out and retry from app launcher"). NEVER name a specific candidate or action.
- "task_complete": screen shows the task is already done; agent should emit done next. Message describes evidence.
- "off_track": agent is operating in the wrong app or unrelated UI state. Message reminds the goal.

CONSTRAINTS:
- Do NOT suggest specific actions (no "click X", no "type Y"). Meta-feedback only.
- Do NOT name candidate IDs (cand_*) — they expire each step.
- "task_complete" fires only with strong visual evidence in the screenshot.
- Be concise: one short sentence in `message`.
"""


def should_reflect(step: int, intent: TaskIntent) -> bool:
    """Gate: only reflect on multi-step tasks at fixed intervals."""
    if not REFLECTION_ENABLED or REFLECTION_INTERVAL <= 0:
        return False
    if intent.explicit_action:
        return False  # single-shot tasks
    if not intent.plan:
        return False  # too-simple task
    if step < REFLECTION_INTERVAL:
        return False  # not enough trajectory yet
    return step % REFLECTION_INTERVAL == 0


def reflect(
    task: str,
    intent: TaskIntent,
    history: list[str],
    image_b64: str,
    fmt: str,
    planning_candidates: list[dict[str, Any]],
    *,
    client,
    model: str,
) -> dict[str, Any]:
    """Emit one reflection signal. Returns {"kind", "message"}.

    Fail-open: any error → kind="on_track" (no-op signal).
    """
    # Re-annotate so reflection sees same view as main think() loop
    try:
        from agent_vlm import annotate_candidates_for_vlm, _ANNOTATION_ENABLED
        if _ANNOTATION_ENABLED and planning_candidates:
            display_image = annotate_candidates_for_vlm(image_b64, planning_candidates)
        else:
            display_image = image_b64
    except Exception:
        display_image = image_b64

    plan_text = "\n".join(f"  {i}. {s}" for i, s in enumerate(intent.plan or [], 1)) or "(none)"
    safe_history = sanitize_history(history[-12:])
    history_text = "\n".join(f"- {line}" for line in safe_history) or "(no actions yet)"

    user_text = (
        f"User task: {task}\n\n"
        f"Plan:\n{plan_text}\n\n"
        f"Recent trajectory (oldest first):\n{history_text}\n\n"
        "Reflect on the trajectory + screenshot. Emit strict JSON."
    )

    mime = "image/jpeg" if fmt == "jpeg" else "image/png"
    tracer = _current_tracer()
    tracer.event("reflection_request", {
        "model": model,
        "history_lines": len(safe_history),
        "user_text": user_text,
    })

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": REFLECTION_SYSTEM_PROMPT},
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
        tracer.event("reflection_error", {"error": str(exc)})
        return {"kind": "on_track", "message": ""}

    raw = response.choices[0].message.content or ""
    parsed = _parse_reflection(raw)
    tracer.event("reflection_response", {"raw": raw, "parsed": parsed})
    return parsed


_VALID_KINDS = {"on_track", "cycle_detected", "task_complete", "off_track"}


def _parse_reflection(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {"kind": "on_track", "message": ""}
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"kind": "on_track", "message": ""}
    if not isinstance(obj, dict):
        return {"kind": "on_track", "message": ""}
    kind = obj.get("kind", "on_track")
    if kind not in _VALID_KINDS:
        kind = "on_track"
    message = str(obj.get("message", ""))[:240]
    return {"kind": kind, "message": message}
