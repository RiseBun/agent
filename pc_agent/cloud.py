"""Cloud-side agent: orchestrates perception → VLM planning → action execution."""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, is_dataclass
from typing import Any

from .actions import ActionValidationError, resolve_action
from .debug import save_ui_debug_image
from .feedback import (
    SCREEN_CHANGE_THRESHOLD,
    action_fingerprint,
    build_execution_result,
    has_recent_action_loop,
    has_recent_wait_loop,
    is_blocked_action as _feedback_is_blocked_action,
    is_unproductive_wait,
    screen_diff_ratio,
    should_block_after_execution,
    summarize,
    summarize_for_history,
    wait_after_action,
)
from .grounding import ground_visible_target, next_ground_candidate_id
from .launch import next_app_launch_action
from .local_client import (
    check_health,
    execute,
)
from .observation import (
    sanitize_history_line,
    typed_text_evidence,
    ui_state_summary,
)
from .intent import infer_task_intent
from .policy import (
    PlanningView,
    build_planning_view,
    can_retry_with_ocr,
    can_retry_with_visual,
    candidate_label,
    pointer_outside_planning_reason,
)
from .advisor import advise, should_advise
from .candidate_view import build_task_candidate_view
from .history import condense_history
from .reflection import reflect, should_reflect
from .success import verify_success
from .state import ScreenState, capture_screen_state, refresh_screen_state
from .trace import start_run
from .vlm import MODEL as _VLM_MODEL, get_client as _get_vlm_client, is_fatal_vlm_error, think


ACTIVE_GROUNDING_ENABLED = os.getenv("ACTIVE_GROUNDING_ENABLED", "1") != "0"


def is_blocked_action(action: dict[str, Any], candidates: list[dict[str, Any]], blocked_actions: set[str]) -> str | None:
    return _feedback_is_blocked_action(action, candidates, blocked_actions, text_evidence=typed_text_evidence)


def _trace_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compact form of candidates for trace events; drops the heavy 'raw' UIA payload."""
    keep = ("id", "source", "role", "text", "bbox", "center", "scope", "confidence", "enabled", "related_text")
    return [{k: c[k] for k in keep if k in c} for c in candidates]


def _trace_count_by_source(candidates: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in candidates:
        src = str(c.get("source") or "?")
        counts[src] = counts.get(src, 0) + 1
    return counts


def _trace_rejected_list(view, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {c.get("id"): c for c in candidates}
    rows: list[dict[str, Any]] = []
    for cid, reason in view.rejected.items():
        cand = by_id.get(cid) or {}
        rows.append({"id": cid, "label": candidate_label(cand) if cand else "", "reason": reason})
    return rows


def try_active_grounding_action(
    action: dict[str, Any],
    *,
    image_b64: str,
    fmt: str,
    width: int,
    height: int,
    candidates: list[dict[str, Any]],
    planning_candidates: list[dict[str, Any]],
    tracer,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Turn a model `ground` request into a normal pointer action on a temporary candidate."""
    if action.get("type") != "ground":
        return None
    target = str(action.get("target") or "").strip()
    pointer_type = action.get("pointer_type", "click")
    if pointer_type not in {"click", "double_click", "right_click"}:
        raise ActionValidationError(f"active grounding pointer_type is invalid: {pointer_type!r}")
    if not ACTIVE_GROUNDING_ENABLED:
        tracer.event("active_grounding_skipped", {"target": target, "reason": "ACTIVE_GROUNDING_ENABLED=0"})
        return None
    candidate_id = next_ground_candidate_id(candidates)
    tracer.event("active_grounding_request", {
        "target": target,
        "pointer_type": pointer_type,
        "candidate_id": candidate_id,
        "candidate_count": len(candidates),
        "planning_count": len(planning_candidates),
    })
    grounded = ground_visible_target(
        image_b64=image_b64,
        fmt=fmt,
        width=width,
        height=height,
        target=target,
        candidates=planning_candidates,
        candidate_id=candidate_id,
        client=_get_vlm_client(),
        model=_VLM_MODEL,
    )
    if grounded is None:
        tracer.event("active_grounding_response", {"target": target, "found": False})
        return None

    new_candidates = [*candidates, grounded]
    new_planning_candidates = [*planning_candidates, grounded]
    pointer_action = {
        "type": pointer_type,
        "candidate_id": grounded["id"],
        "reason": action.get("reason", "active visual grounding target"),
        "grounded_from": {"target": target, "reason": action.get("reason", "")},
    }
    tracer.event("active_grounding_response", {
        "target": target,
        "found": True,
        "candidate": _trace_candidates([grounded])[0],
        "action": pointer_action,
    })
    return pointer_action, new_candidates, new_planning_candidates


def run_dump_only(
    task: str,
    *,
    debug_image: bool = False,
    debug_dir: str = "debug_observations",
    visual: bool = True,
    ocr: bool = True,
) -> None:
    state = capture_screen_state(
        include_ocr=ocr,
        include_visual=visual,
        disable_visual=not visual,
    )
    payload = {
        "task": task,
        "screen": {"width": state.width, "height": state.height, "format": state.fmt},
        "foreground": state.foreground_info,
        "ocr_candidates": ocr,
        "visual_candidates": state.include_visual,
        "candidates": state.candidates,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if debug_image:
        path = save_ui_debug_image(state.image_b64, state.candidates, debug_dir)
        print(f"\n[debug image] {path}")


def run(
    task: str,
    max_steps: int = 30,
    *,
    force_visual: bool = False,
    disable_visual: bool = False,
    disable_ocr: bool = False,
) -> None:
    print(f"[task] {task}")
    intent = infer_task_intent(task)
    tracer = start_run(task)
    tracer.event("note", {
        "intent": asdict(intent) if is_dataclass(intent) else None,
        "config": {
            "max_steps": max_steps,
            "force_visual": force_visual,
            "disable_visual": disable_visual,
            "disable_ocr": disable_ocr,
        },
    })
    history: list[str] = []
    blocked_actions: set[str] = set()
    app_launch_queue: list[dict[str, Any]] = []
    app_launch_attempted: set[str] = set()
    next_state: ScreenState | None = None
    final_status = "stopped"
    final_reason = f"reached max_steps={max_steps} without done/fail"
    rejected_dones = 0  # bounded retry: max 2 harness rejections before accepting model's done
    consecutive_errors = 0
    max_consecutive_errors = int(os.getenv("MAX_CONSECUTIVE_ERRORS", "5"))

    try:
        health = check_health()
        tracer.event("local_health", {"status": health.get("status", "ok"), "local_url": os.getenv("LOCAL_URL", "http://127.0.0.1:8765")})
    except Exception as exc:
        msg = f"local executor unavailable: {exc}. Start run_local.ps1 before running pc_agent.cloud."
        print(f"\n[FAIL] {msg}")
        tracer.event("local_health_failed", {"error": str(exc), "local_url": os.getenv("LOCAL_URL", "http://127.0.0.1:8765")})
        tracer.end("fail", msg)
        return

    # Inject plan checklist at the top of history so the model sees it first.
    if intent.plan:
        plan_text = "[TASK PLAN]\n" + "\n".join(f"  {i}. {step}" for i, step in enumerate(intent.plan, 1))
        plan_text += "\nUpdate your 'reason' field with [step N of M] notation showing which step you're on."
        history.append(plan_text)

    for step in range(1, max_steps + 1):
        tracer.set_step(step)
        tracer.event("step_start", {"step": step})
        include_ocr = not disable_ocr
        include_visual = force_visual or not disable_visual
        try:
            if next_state is None:
                state = capture_screen_state(
                    include_ocr=include_ocr,
                    include_visual=include_visual,
                    disable_visual=disable_visual,
                )
            else:
                state = refresh_screen_state(
                    next_state,
                    include_ocr=include_ocr,
                    include_visual=include_visual,
                    disable_visual=disable_visual,
                )
                next_state = None
            image_b64 = state.image_b64
            width = state.width
            height = state.height
            fmt = state.fmt
            ui_elements = state.ui_elements
            foreground_info = state.foreground_info
            candidates = state.candidates
            include_ocr = state.include_ocr
            include_visual = state.include_visual
        except Exception as exc:
            print(f"[step {step}] local state failed: {exc}")
            tracer.event("action_error", {"phase": "perception", "error": str(exc)})
            consecutive_errors += 1
            if consecutive_errors >= max_consecutive_errors:
                msg = f"aborted: {consecutive_errors} consecutive errors (latest phase: perception)"
                print(f"\n[FAIL] {msg}")
                tracer.event("aborted_too_many_errors", {"count": consecutive_errors, "phase": "perception", "step": step})
                tracer.end("fail", msg)
                return
            time.sleep(0.8)
            continue

        shot_path = tracer.save_screenshot(image_b64, "before")
        tracer.event("perception", {
            "width": width, "height": height,
            "ui_elements": len(ui_elements),
            "foreground_process": (foreground_info or {}).get("process_name", ""),
            "foreground_title": (foreground_info or {}).get("title", ""),
            "include_ocr": include_ocr,
            "include_visual": include_visual,
            "screenshot_path": shot_path,
        })
        tracer.event("candidates", {
            "total": len(candidates),
            "by_source": _trace_count_by_source(candidates),
            "candidates": _trace_candidates(candidates),
        })

        if has_recent_wait_loop(history):
            history.append("(you have waited repeatedly; choose a non-wait action next.)")
        if has_recent_action_loop(history):
            history.append("(you repeated the same action; choose a different element/action or fail.)")
        history = history[-50:]

        raw_action: dict[str, Any] | None = None
        resolved_action: dict[str, Any] | None = None
        deterministic_action = next_app_launch_action(
            task, intent, candidates, history, foreground_info, app_launch_queue, app_launch_attempted
        )
        if deterministic_action is not None:
            raw_action = deterministic_action
            resolved_action = dict(deterministic_action)
            tracer.event("deterministic_action_planned", {
                "action": resolved_action,
                "reason": "requested app is not foreground; using Windows search launch path",
            })

        view = build_planning_view(task, candidates, history, foreground_info)
        planning_candidates = build_task_candidate_view(view.visible, intent, task)
        model_view = PlanningView(visible=planning_candidates, rejected=view.rejected)
        tracer.event("planning_view", {
            "visible": len(view.visible),
            "sent_to_vlm": len(planning_candidates),
            "rejected": len(view.rejected),
            "rejected_list": _trace_rejected_list(view, candidates),
        })
        hidden_candidate_rejections = 0

        for attempt in range(1, 4) if raw_action is None else ():
            try:
                candidate = think(
                    task, image_b64, fmt, width, height,
                    candidates, history, blocked_actions, intent, planning_candidates,
                )
            except Exception as exc:
                print(f"[step {step}] VLM error: {exc}")
                tracer.event("vlm_error", {"error": str(exc), "fatal": is_fatal_vlm_error(exc), "phase": "primary"})
                if is_fatal_vlm_error(exc):
                    print("\n[FAIL] VLM access denied. Check DASHSCOPE_API_KEY, VLM_MODEL, account permissions, or quota.")
                    tracer.end("fail", f"VLM access denied: {exc}")
                    return
                history = (history + [f"(model returned invalid JSON/action: {exc})"])[-50:]
                time.sleep(0.5)
                continue

            if is_unproductive_wait(candidate, history):
                print(f"[step {step}] rejected wait -- no real action has been taken yet")
                tracer.event("action_rejected", {"action_type": candidate.get("type"), "action": candidate, "reason": "unproductive wait: no real action has been taken yet"})
                history = (history + ["(invalid wait: waiting will not start the task. Choose an element, key path, or fail.)"])[-50:]
                continue

            if candidate.get("type") == "ground":
                try:
                    grounded_result = try_active_grounding_action(
                        candidate,
                        image_b64=image_b64,
                        fmt=fmt,
                        width=width,
                        height=height,
                        candidates=candidates,
                        planning_candidates=planning_candidates,
                        tracer=tracer,
                    )
                except Exception as exc:
                    print(f"[step {step}] active grounding error: {exc}")
                    tracer.event("vlm_error", {"error": str(exc), "fatal": is_fatal_vlm_error(exc), "phase": "active_grounding"})
                    if is_fatal_vlm_error(exc):
                        print("\n[FAIL] VLM access denied during active grounding. Check DASHSCOPE_API_KEY, VLM_MODEL, account permissions, or quota.")
                        tracer.end("fail", f"VLM access denied during active grounding: {exc}")
                        return
                    history = (history + [f"(active grounding failed: {exc}. Use keyboard navigation or fail.)"])[-50:]
                    continue
                if grounded_result is None:
                    target = candidate.get("target", "")
                    print(f"[step {step}] active grounding found no target -- {target}")
                    history = (history + [f"(active grounding found no visible target for {sanitize_history_line(str(target))}; use keyboard navigation or fail.)"])[-50:]
                    continue
                candidate, candidates, planning_candidates = grounded_result
                model_view = PlanningView(visible=planning_candidates, rejected=view.rejected)

            reject_reason = pointer_outside_planning_reason(candidate, model_view, candidates)
            if reject_reason:
                hidden_candidate_rejections += 1
                print(f"[step {step}] rejected candidate -- {reject_reason}")
                tracer.event("action_rejected", {"action_type": candidate.get("type"), "action": candidate, "reason": reject_reason})
                history = (history + [f"(blocked candidate: {sanitize_history_line(reject_reason)})"])[-50:]
                view = build_planning_view(task, candidates, history, foreground_info)
                planning_candidates = build_task_candidate_view(view.visible, intent, task)
                model_view = PlanningView(visible=planning_candidates, rejected=view.rejected)
                if hidden_candidate_rejections >= 2:
                    history = (history + ["(insufficient foreground candidates: upgrade candidate sources before choosing another pointer action.)"])[-50:]
                    break
                continue

            blocked_fingerprint = is_blocked_action(candidate, candidates, blocked_actions)
            if blocked_fingerprint:
                print(f"[step {step}] rejected repeated action -- {blocked_fingerprint}")
                tracer.event("action_blocked", {"fingerprint": blocked_fingerprint, "action": candidate})
                history = (history + [f"(blocked repeated action: {blocked_fingerprint}. Choose a different element/action or fail.)"])[-50:]
                continue

            try:
                resolved = resolve_action(candidate, planning_candidates)
            except Exception as exc:
                print(f"[step {step}] invalid element action: {exc}")
                tracer.event("action_rejected", {"action_type": candidate.get("type"), "action": candidate, "reason": f"resolve_action failed: {exc}"})
                history = (history + [f"(invalid element action: {exc})"])[-50:]
                continue

            # Pre-execution advisor: catches reason/action decoupling on risky pointer
            # actions (OCR single chars, text-role candidates, after recent rejections).
            # Skipped on the last attempt to avoid blocking the agent indefinitely.
            advise_now, gate_reason = should_advise(candidate, candidates, intent, history)
            if advise_now and attempt < 3:
                cand_obj = next((c for c in candidates if c.get("id") == candidate.get("candidate_id")), None)
                verdict = advise(
                    task, image_b64, fmt, intent, candidate, cand_obj,
                    history, planning_candidates,
                    client=_get_vlm_client(), model=_VLM_MODEL,
                )
                if verdict["verdict"] == "refute":
                    print(f"[step {step}] advisor refuted -- {verdict['reason']} (gate: {gate_reason})")
                    tracer.event("advisor_refuted", {
                        "action": candidate, "reason": verdict["reason"], "gate": gate_reason,
                    })
                    history = (history + [f"(advisor refuted {candidate_label(cand_obj) if cand_obj else candidate.get('candidate_id')}: {sanitize_history_line(verdict['reason'])})"])[-50:]
                    continue

            raw_action = candidate
            resolved_action = resolved
            tracer.event("action_planned", {"action": resolved_action, "raw": candidate})
            break

        if raw_action is None or resolved_action is None:
            time.sleep(0.8)
            continue

        if raw_action.get("type") == "fail" and can_retry_with_visual(include_visual, force_visual, disable_visual):
            print(f"[step {step}] retry with visual candidates -- fast UIA/OCR path returned fail")
            tracer.event("retry", {"with": "visual", "reason": "fast UIA/OCR path returned fail"})
            try:
                retry_state = refresh_screen_state(
                    state,
                    include_ocr=include_ocr,
                    include_visual=True,
                    disable_visual=disable_visual,
                )
                retry_all_candidates = retry_state.candidates
                retry_include_ocr = retry_state.include_ocr
                retry_include_visual = retry_state.include_visual
                retry_foreground_info = retry_state.foreground_info
                retry_history = history + ["(retry with visual candidates)"]
                retry_view = build_planning_view(task, retry_all_candidates, retry_history, retry_foreground_info)
                retry_candidates = build_task_candidate_view(retry_view.visible, intent, task)
                retry_model_view = PlanningView(visible=retry_candidates, rejected=retry_view.rejected)
                retry_action = think(
                    task, image_b64, fmt, width, height,
                    retry_all_candidates, retry_history, blocked_actions, intent, retry_candidates,
                )
                if retry_action.get("type") == "ground":
                    grounded_result = try_active_grounding_action(
                        retry_action,
                        image_b64=image_b64,
                        fmt=fmt,
                        width=width,
                        height=height,
                        candidates=retry_all_candidates,
                        planning_candidates=retry_candidates,
                        tracer=tracer,
                    )
                    if grounded_result is None:
                        raise ActionValidationError("active grounding failed during visual retry")
                    retry_action, retry_all_candidates, retry_candidates = grounded_result
                    retry_model_view = PlanningView(visible=retry_candidates, rejected=retry_view.rejected)
                hidden_reason = pointer_outside_planning_reason(retry_action, retry_model_view, retry_all_candidates)
                if hidden_reason:
                    raise ActionValidationError(hidden_reason)
                retry_resolved_action = resolve_action(retry_action, retry_candidates)
                candidates = retry_all_candidates
                include_ocr = retry_include_ocr
                include_visual = retry_include_visual
                foreground_info = retry_foreground_info
                raw_action = retry_action
                resolved_action = retry_resolved_action
                tracer.event("action_planned", {"action": resolved_action, "raw": raw_action, "phase": "visual_retry"})
            except Exception as exc:
                tracer.event("vlm_error", {"error": str(exc), "fatal": is_fatal_vlm_error(exc), "phase": "visual_retry"})
                if is_fatal_vlm_error(exc):
                    print(f"[step {step}] VLM error: {exc}")
                    print("\n[FAIL] VLM access denied. Check DASHSCOPE_API_KEY, VLM_MODEL, account permissions, or quota.")
                    tracer.end("fail", f"VLM access denied: {exc}")
                    return
                history = (history + [f"(visual retry failed: {exc})"])[-50:]

        if raw_action.get("type") == "fail" and can_retry_with_ocr(include_ocr, disable_ocr):
            print(f"[step {step}] retry with OCR candidates -- UIA-only path returned fail")
            tracer.event("retry", {"with": "ocr", "reason": "UIA-only path returned fail"})
            try:
                retry_state = refresh_screen_state(
                    state,
                    include_ocr=True,
                    include_visual=include_visual,
                    disable_visual=disable_visual,
                )
                retry_all_candidates = retry_state.candidates
                retry_include_ocr = retry_state.include_ocr
                retry_include_visual = retry_state.include_visual
                retry_foreground_info = retry_state.foreground_info
                retry_history = history + ["(retry with ocr candidates)"]
                retry_view = build_planning_view(task, retry_all_candidates, retry_history, retry_foreground_info)
                retry_candidates = build_task_candidate_view(retry_view.visible, intent, task)
                retry_model_view = PlanningView(visible=retry_candidates, rejected=retry_view.rejected)
                retry_action = think(
                    task, image_b64, fmt, width, height,
                    retry_all_candidates, retry_history, blocked_actions, intent, retry_candidates,
                )
                if retry_action.get("type") == "ground":
                    grounded_result = try_active_grounding_action(
                        retry_action,
                        image_b64=image_b64,
                        fmt=fmt,
                        width=width,
                        height=height,
                        candidates=retry_all_candidates,
                        planning_candidates=retry_candidates,
                        tracer=tracer,
                    )
                    if grounded_result is None:
                        raise ActionValidationError("active grounding failed during ocr retry")
                    retry_action, retry_all_candidates, retry_candidates = grounded_result
                    retry_model_view = PlanningView(visible=retry_candidates, rejected=retry_view.rejected)
                hidden_reason = pointer_outside_planning_reason(retry_action, retry_model_view, retry_all_candidates)
                if hidden_reason:
                    raise ActionValidationError(hidden_reason)
                retry_resolved_action = resolve_action(retry_action, retry_candidates)
                candidates = retry_all_candidates
                include_ocr = retry_include_ocr
                include_visual = retry_include_visual
                foreground_info = retry_foreground_info
                raw_action = retry_action
                resolved_action = retry_resolved_action
                tracer.event("action_planned", {"action": resolved_action, "raw": raw_action, "phase": "ocr_retry"})
            except Exception as exc:
                tracer.event("vlm_error", {"error": str(exc), "fatal": is_fatal_vlm_error(exc), "phase": "ocr_retry"})
                if is_fatal_vlm_error(exc):
                    print(f"[step {step}] VLM error: {exc}")
                    print("\n[FAIL] VLM access denied. Check DASHSCOPE_API_KEY, VLM_MODEL, account permissions, or quota.")
                    tracer.end("fail", f"VLM access denied: {exc}")
                    return
                history = (history + [f"(ocr retry failed: {exc})"])[-50:]

        if raw_action.get("type") in {"done", "fail"}:
            summary = summarize(raw_action)
            print(f"[step {step}] {summary}")
            tracer.event("terminal", {"status": raw_action["type"], "reason": raw_action.get("reason", ""), "action": raw_action})
            if raw_action["type"] == "done":
                # Verify deterministic success criteria before accepting done.
                # Catches false-positive done (e.g. message typed but not sent).
                success = verify_success(intent, candidates, foreground_info)
                if success["checked"] and not success["all_passed"] and rejected_dones < 2:
                    rejected_dones += 1
                    failed_str = "; ".join(success["failed"])
                    passed_str = "; ".join(success["passed"]) or "none"
                    print(f"[step {step}] done rejected ({rejected_dones}/2) -- criteria failed: {failed_str}")
                    tracer.event("done_rejected", {
                        "rejection_count": rejected_dones,
                        "failed": success["failed"],
                        "passed": success["passed"],
                        "model_reason": raw_action.get("reason", ""),
                    })
                    history = (history + [
                        f"(harness rejected your `done`: FAILED [{failed_str}]; passed [{passed_str}]. "
                        "Continue working — only emit done when ALL criteria are satisfied. "
                        "For message tasks, the message text must appear in chat history (NOT just the input field) after pressing Send/Enter.)"
                    ])[-50:]
                    next_state = None  # force fresh perception on retry
                    continue
                if success["checked"]:
                    print(f"[step {step}] done verified -- criteria passed: {'; '.join(success['passed'])}")
                    tracer.event("done_verified", {"passed": success["passed"]})
                print(f"\n[DONE] {raw_action.get('reason', '')}")
                tracer.end("done", raw_action.get("reason", ""))
            else:
                print(f"\n[FAIL] {raw_action.get('reason', '')}")
                tracer.end("fail", raw_action.get("reason", ""))
            return

        summary = summarize(resolved_action)
        history_summary = summarize_for_history(resolved_action)
        print(f"[step {step}] {summary}")

        try:
            execute(resolved_action)
            tracer.event("action_executed", {"action": resolved_action, "raw": raw_action})
            consecutive_errors = 0  # reset on successful execution
        except Exception as exc:
            print(f"[step {step}] executor error: {exc}")
            tracer.event("action_error", {"phase": "execute", "error": str(exc), "action": resolved_action})
            consecutive_errors += 1
            if consecutive_errors >= max_consecutive_errors:
                msg = f"aborted: {consecutive_errors} consecutive errors (latest phase: execute)"
                print(f"\n[FAIL] {msg}")
                tracer.event("aborted_too_many_errors", {"count": consecutive_errors, "phase": "execute", "step": step})
                tracer.end("fail", msg)
                return
            history = (history + [f"{history_summary} [executor error: {exc}]"])[-50:]
            time.sleep(0.5)
            continue

        time.sleep(wait_after_action(resolved_action))
        try:
            after_state = capture_screen_state(
                include_ocr=include_ocr,
                include_visual=include_visual,
                disable_visual=disable_visual,
            )
            diff_ratio = screen_diff_ratio(image_b64, after_state.image_b64)
            text_evidence = (
                typed_text_evidence(resolved_action.get("text", ""), after_state.candidates)
                if resolved_action.get("type") == "type"
                else ""
            )
            state = ui_state_summary(after_state.candidates, typed_text=resolved_action.get("text") if resolved_action.get("type") == "type" else None)
            result = build_execution_result(
                resolved_action,
                diff_ratio=diff_ratio,
                text_evidence=text_evidence,
                state=state,
            )
            feedback = result.feedback
            history_feedback = result.history_feedback
            print(f"[step {step}] {feedback}")
            state_line = f"(state evidence: {state})" if state else ""
            if state_line:
                print(f"[step {step}] {state_line}")
            after_shot_path = tracer.save_screenshot(after_state.image_b64, "after")
            tracer.event("feedback", {
                "diff_ratio": diff_ratio,
                "changed": result.changed,
                "type_failed": result.type_failed,
                "typed_text_visible": result.typed_text_visible,
                "text_evidence": text_evidence,
                "state": state,
                "feedback": feedback,
                "screenshot_path": after_shot_path,
            })
            history_additions = [history_summary, history_feedback]
            if state_line:
                history_additions.append(state_line)
                if resolved_action.get("type") == "type" and text_evidence:
                    fingerprint = action_fingerprint(resolved_action)
                    if fingerprint:
                        blocked_actions.add(fingerprint)
                        history_additions.append(f"(blocked duplicate text action: {fingerprint}; return done if the task is complete.)")
            history = (history + history_additions)[-50:]
            if should_block_after_execution(resolved_action) and diff_ratio >= SCREEN_CHANGE_THRESHOLD:
                fingerprint = action_fingerprint(raw_action, candidates)
                if fingerprint:
                    blocked_actions.add(fingerprint)
            next_state = after_state
        except Exception as exc:
            print(f"[step {step}] feedback failed: {exc}")
            tracer.event("action_error", {"phase": "feedback", "error": str(exc)})
            consecutive_errors += 1
            if consecutive_errors >= max_consecutive_errors:
                msg = f"aborted: {consecutive_errors} consecutive errors (latest phase: feedback)"
                print(f"\n[FAIL] {msg}")
                tracer.event("aborted_too_many_errors", {"count": consecutive_errors, "phase": "feedback", "step": step})
                tracer.end("fail", msg)
                return
            history = (history + [history_summary, f"(feedback failed: {exc})"])[-50:]
            time.sleep(0.4)
        # Phase 4 reflection: every N steps, examine trajectory + latest screen.
        # Runs BEFORE condense so the reflection note is part of any compression.
        # Cycle/off-track signals nudge strategy shifts; on_track is silent.
        if should_reflect(step, intent):
            refl_image = next_state.image_b64 if next_state is not None else image_b64
            refl_fmt = next_state.fmt if next_state is not None else fmt
            refl_cands = next_state.candidates if next_state is not None else candidates
            try:
                reflection = reflect(
                    task, intent, history, refl_image, refl_fmt, refl_cands,
                    client=_get_vlm_client(), model=_VLM_MODEL,
                )
            except Exception as exc:
                reflection = {"kind": "on_track", "message": ""}
                tracer.event("reflection_error", {"error": str(exc)})
            kind = reflection.get("kind", "on_track")
            msg = reflection.get("message", "")
            if kind != "on_track" and msg:
                print(f"[step {step}] reflection [{kind}]: {msg}")
                history.append(f"(reflection [{kind}]: {msg})")
                if kind == "task_complete":
                    history.append("(reflection thinks task is complete — verify against success criteria and emit done if you agree.)")

        # End-of-step: condense history when it grows past max_size, preserving
        # the task plan (head) and recent feedback (tail).
        history_before = len(history)
        history = condense_history(history)
        if len(history) < history_before:
            tracer.event("history_condensed", {"before": history_before, "after": len(history)})
        tracer.event("step_end", {"step": step})

    print(f"\n[STOP] reached max_steps={max_steps} without done/fail")
    tracer.end(final_status, final_reason)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cloud VLM agent that selects UIA element ids.")
    parser.add_argument("task", help='natural language task, e.g. "open notepad and type hello"')
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--dump-only", action="store_true", help="print the current UI Automation tree and do not execute")
    parser.add_argument("--debug-image", action="store_true", help="save a screenshot annotated with UIA element ids")
    parser.add_argument("--debug-dir", default="debug_observations", help="directory for annotated debug screenshots")
    parser.add_argument("--visual", action="store_true", help="force OmniParser visual candidates for this run")
    parser.add_argument("--no-visual", action="store_true", help="disable OmniParser visual candidates for dump mode")
    parser.add_argument("--no-ocr", action="store_true", help="disable OCR candidates for this run")
    args = parser.parse_args()

    if args.dump_only:
        run_dump_only(args.task, debug_image=args.debug_image, debug_dir=args.debug_dir, visual=not args.no_visual, ocr=not args.no_ocr)
    else:
        run(args.task, args.max_steps, force_visual=args.visual, disable_visual=args.no_visual, disable_ocr=args.no_ocr)
