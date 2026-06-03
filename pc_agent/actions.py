from __future__ import annotations

import math
from numbers import Real
from typing import Any


POINTER_ACTIONS = {"click", "double_click", "right_click"}
DRAG_ACTIONS = {"drag"}
HOLD_KEY_ACTIONS = {"hold_key"}
GROUND_ACTIONS = {"ground"}
EXECUTOR_POINTER_ACTIONS = POINTER_ACTIONS | {"move"}
EXECUTOR_ACTIONS = (
    EXECUTOR_POINTER_ACTIONS
    | {"type", "key", "hotkey", "scroll", "wait"}
    | DRAG_ACTIONS
    | HOLD_KEY_ACTIONS
)
TERMINAL_ACTIONS = {"done", "fail"}
MODEL_ACTIONS = (
    POINTER_ACTIONS
    | {"type", "key", "hotkey", "scroll", "wait"}
    | DRAG_ACTIONS
    | HOLD_KEY_ACTIONS
    | TERMINAL_ACTIONS
    | GROUND_ACTIONS
)
ALL_ACTIONS = EXECUTOR_ACTIONS | TERMINAL_ACTIONS
SCROLL_DIRECTIONS = {"up", "down"}
MAX_WAIT_SECONDS = 10.0
MAX_HOLD_KEY_SECONDS = 10.0


class ActionValidationError(ValueError):
    pass


def validate_action(action: dict[str, Any], *, allow_terminal: bool = False) -> dict[str, Any]:
    """Validate an executor action: pointer actions carry pixel x/y."""
    if not isinstance(action, dict):
        raise ActionValidationError("action must be a JSON object")

    action_type = action.get("type")
    allowed = ALL_ACTIONS if allow_terminal else EXECUTOR_ACTIONS
    if action_type not in allowed:
        raise ActionValidationError(f"unknown action type: {action_type!r}")

    if action_type in EXECUTOR_POINTER_ACTIONS:
        _require_pixel(action, "x", action_type)
        _require_pixel(action, "y", action_type)
    elif action_type in DRAG_ACTIONS:
        _require_pixel(action, "from_x", action_type)
        _require_pixel(action, "from_y", action_type)
        _require_pixel(action, "to_x", action_type)
        _require_pixel(action, "to_y", action_type)
    else:
        _validate_non_pointer(action_type, action)

    return action


def validate_model_action(action: dict[str, Any]) -> dict[str, Any]:
    """Validate an action returned by the VLM: pointer actions carry candidate_id, not x/y."""
    if not isinstance(action, dict):
        raise ActionValidationError("action must be a JSON object")

    action_type = action.get("type")
    if action_type not in MODEL_ACTIONS:
        raise ActionValidationError(f"unknown action type from model: {action_type!r}")

    if action_type in POINTER_ACTIONS:
        candidate_id = action.get("candidate_id") or action.get("element_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ActionValidationError(f"{action_type} requires candidate_id")
        action["candidate_id"] = candidate_id
        if "x" in action or "y" in action:
            raise ActionValidationError(f"{action_type} must use candidate_id, not x/y")
    elif action_type in DRAG_ACTIONS:
        from_id = action.get("from_candidate_id")
        to_id = action.get("to_candidate_id")
        if not isinstance(from_id, str) or not from_id:
            raise ActionValidationError("drag requires from_candidate_id")
        if not isinstance(to_id, str) or not to_id:
            raise ActionValidationError("drag requires to_candidate_id")
        if any(k in action for k in ("x", "y", "from_x", "from_y", "to_x", "to_y")):
            raise ActionValidationError("drag must use candidate_ids, not raw coords")
    elif action_type in GROUND_ACTIONS:
        target = action.get("target")
        if not isinstance(target, str) or not target.strip():
            raise ActionValidationError("ground requires non-empty target")
        action["target"] = target.strip()
        pointer_type = action.get("pointer_type", "click")
        if pointer_type not in POINTER_ACTIONS:
            raise ActionValidationError("ground pointer_type must be click, double_click, or right_click")
        action["pointer_type"] = pointer_type
        forbidden = {"x", "y", "candidate_id", "element_id", "bbox", "box", "point", "xyxy"}
        if any(key in action for key in forbidden):
            raise ActionValidationError("ground must describe a target, not raw coords or candidate_id")
    else:
        _validate_non_pointer(action_type, action)

    return action


def resolve_action(action: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Translate a model pointer/drag action (candidate_id) into an executor action (x, y)."""
    action_type = action.get("type")

    if action_type in POINTER_ACTIONS:
        candidate_id = action["candidate_id"]
        candidate = _lookup_candidate(candidate_id, candidates)
        x, y = _candidate_xy(candidate, candidate_id)
        return {
            "type": action_type,
            "x": x,
            "y": y,
            "reason": action.get("reason", ""),
            "candidate_id": candidate_id,
            "candidate": _candidate_label(candidate),
        }

    if action_type in DRAG_ACTIONS:
        from_id = action["from_candidate_id"]
        to_id = action["to_candidate_id"]
        from_cand = _lookup_candidate(from_id, candidates)
        to_cand = _lookup_candidate(to_id, candidates)
        from_x, from_y = _candidate_xy(from_cand, from_id)
        to_x, to_y = _candidate_xy(to_cand, to_id)
        return {
            "type": "drag",
            "from_x": from_x,
            "from_y": from_y,
            "to_x": to_x,
            "to_y": to_y,
            "reason": action.get("reason", ""),
            "from_candidate_id": from_id,
            "to_candidate_id": to_id,
            "candidate": f"{_candidate_label(from_cand)} -> {_candidate_label(to_cand)}",
        }

    return dict(action)


def _lookup_candidate(candidate_id: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    candidate = next((item for item in candidates if item.get("id") == candidate_id), None)
    if candidate is None:
        raise ActionValidationError(f"candidate_id not found in current candidates: {candidate_id}")
    return candidate


def _candidate_xy(candidate: dict[str, Any], candidate_id: str) -> tuple[int, int]:
    center = candidate.get("center") or _center_from_bbox(candidate.get("bbox", {}))
    x = center.get("x")
    y = center.get("y")
    if not isinstance(x, int) or not isinstance(y, int) or x < 0 or y < 0:
        raise ActionValidationError(f"candidate_id has invalid center: {candidate_id}")
    return x, y


def _validate_non_pointer(action_type: str, action: dict[str, Any]) -> None:
    if action_type == "type":
        text = action.get("text")
        if not isinstance(text, str) or text == "":
            raise ActionValidationError("type requires non-empty text")
    elif action_type == "key":
        key = action.get("key")
        if not isinstance(key, str) or key == "":
            raise ActionValidationError("key requires a non-empty key")
    elif action_type == "hotkey":
        keys = action.get("keys")
        if not isinstance(keys, list) or not keys or not all(isinstance(k, str) and k for k in keys):
            raise ActionValidationError("hotkey requires a non-empty list of keys")
    elif action_type == "scroll":
        direction = action.get("direction")
        if direction not in SCROLL_DIRECTIONS:
            raise ActionValidationError("scroll requires direction 'up' or 'down'")
        amount = action.get("amount", 3)
        if not isinstance(amount, int) or amount <= 0:
            raise ActionValidationError("scroll amount must be a positive integer")
    elif action_type == "wait":
        seconds = action.get("seconds", 0.5)
        if not isinstance(seconds, (int, float)) or seconds < 0 or seconds > MAX_WAIT_SECONDS:
            raise ActionValidationError(f"wait seconds must be between 0 and {MAX_WAIT_SECONDS:g}")
    elif action_type == "hold_key":
        key = action.get("key")
        if not isinstance(key, str) or not key:
            raise ActionValidationError("hold_key requires a non-empty key")
        seconds = action.get("seconds", 1.0)
        if not isinstance(seconds, (int, float)) or seconds <= 0 or seconds > MAX_HOLD_KEY_SECONDS:
            raise ActionValidationError(f"hold_key seconds must be between 0 and {MAX_HOLD_KEY_SECONDS:g}")
    elif action_type in TERMINAL_ACTIONS:
        reason = action.get("reason", "")
        if reason is not None and not isinstance(reason, str):
            raise ActionValidationError(f"{action_type} reason must be a string")


def _require_pixel(action: dict[str, Any], name: str, action_type: str) -> None:
    value = action.get(name)
    if not isinstance(value, int) or value < 0:
        raise ActionValidationError(f"{action_type} requires non-negative integer {name}")


def _center_from_bbox(bbox: dict[str, Any]) -> dict[str, int]:
    return {
        "x": int((bbox.get("x1", 0) + bbox.get("x2", 0)) // 2),
        "y": int((bbox.get("y1", 0) + bbox.get("y2", 0)) // 2),
    }


def _candidate_label(candidate: dict[str, Any]) -> str:
    text = " ".join(str(candidate.get("text") or "").split())
    if len(text) > 80:
        text = text[:79] + "..."
    role = candidate.get("role") or "unknown"
    source = candidate.get("source") or "unknown"
    return f"{source}:{role}:{text}" if text else f"{source}:{role}"


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
