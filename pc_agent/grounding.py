"""Active visual grounding fallback for sparse candidate pools."""
from __future__ import annotations

import json
import math
import re
from typing import Any

from .candidates import center_from_bbox, normalize_bbox
from .observation import format_candidates
from .policy import short_text
from .vlm import MODEL, get_client, parse_json_object


GROUNDING_SYSTEM_PROMPT = """You are a visual grounding module for a Windows desktop agent.

You receive a raw screenshot and a target description. Locate the visible UI target in screen pixels.

Return exactly one strict JSON object. No prose, no markdown.

Schema when found:
{"found":true,"bbox":{"x1":10,"y1":20,"x2":110,"y2":70},"confidence":0.8,"reason":"..."}

Schema when not found:
{"found":false,"confidence":0.0,"reason":"..."}

Rules:
- Coordinates are absolute screen pixels for the screenshot resolution.
- Prefer a tight bbox around the clickable visual target.
- If only a point is obvious, return {"point":{"x":...,"y":...}} instead of bbox.
- Do not use candidate ids. This module creates one new candidate only when visual evidence is clear.
"""

MIN_GROUNDING_CONFIDENCE = 0.35
POINT_BOX_SIZE = 32


def ground_visible_target(
    *,
    image_b64: str,
    fmt: str,
    width: int,
    height: int,
    target: str,
    candidates: list[dict[str, Any]] | None = None,
    candidate_id: str = "cand_ground_1",
    client: Any | None = None,
    model: str = MODEL,
) -> dict[str, Any] | None:
    """Ask the VLM to visually locate a target and return a temporary candidate."""
    target = " ".join(str(target or "").split())
    if not target:
        return None

    response = _request_grounding(
        image_b64=image_b64,
        fmt=fmt,
        width=width,
        height=height,
        target=target,
        candidates=candidates or [],
        client=client or get_client(),
        model=model,
    )
    return candidate_from_grounding_response(
        response,
        target=target,
        width=width,
        height=height,
        candidate_id=candidate_id,
    )


def candidate_from_grounding_response(
    response: str | dict[str, Any],
    *,
    target: str,
    width: int,
    height: int,
    candidate_id: str,
) -> dict[str, Any] | None:
    """Normalize a grounding response into the same shape as other candidates."""
    payload = parse_grounding_response(response)
    if not payload.get("found", False):
        return None
    confidence = _bounded_float(payload.get("confidence"), default=0.5)
    if confidence < MIN_GROUNDING_CONFIDENCE:
        return None

    bbox = _extract_bbox(payload, width=width, height=height)
    if bbox is None:
        bbox = _bbox_from_point(payload.get("point"), width=width, height=height)
    if bbox is None:
        return None
    bbox = _clamp_bbox(bbox, width=width, height=height)
    if bbox is None:
        return None

    return {
        "id": candidate_id,
        "source": "grounding",
        "source_id": candidate_id,
        "role": "visual_target",
        "text": short_text(target, 120),
        "bbox": bbox,
        "center": center_from_bbox(bbox),
        "enabled": True,
        "confidence": confidence,
        "raw_role": "active_grounding",
        "raw": {
            "target": target,
            "reason": str(payload.get("reason") or "")[:300],
            "payload": _compact_payload(payload),
        },
    }


def parse_grounding_response(response: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(response, dict):
        return response
    return parse_json_object(str(response or ""))


def next_ground_candidate_id(candidates: list[dict[str, Any]]) -> str:
    max_id = 0
    for item in candidates:
        cid = str(item.get("id") or "")
        match = re.fullmatch(r"cand_ground_(\d+)", cid)
        if match:
            max_id = max(max_id, int(match.group(1)))
    return f"cand_ground_{max_id + 1}"


def _extract_bbox(payload: dict[str, Any], *, width: int, height: int) -> dict[str, int] | None:
    value = (
        payload.get("bbox")
        or payload.get("box")
        or payload.get("bbox_2d")
        or payload.get("box_2d")
        or payload.get("xyxy")
    )
    if isinstance(value, dict):
        keys = ("x1", "y1", "x2", "y2")
        if all(k in value for k in keys):
            raw = [value[k] for k in keys]
            try:
                floats = [float(v) for v in raw]
            except (TypeError, ValueError):
                return normalize_bbox(value, width=width, height=height)
            if all(0.0 <= v <= 1.5 for v in floats):
                return normalize_bbox(floats, width=width, height=height)
        return normalize_bbox(value, width=width, height=height)
    return normalize_bbox(value, width=width, height=height)


def _request_grounding(
    *,
    image_b64: str,
    fmt: str,
    width: int,
    height: int,
    target: str,
    candidates: list[dict[str, Any]],
    client: Any,
    model: str,
) -> dict[str, Any]:
    mime = "image/jpeg" if fmt == "jpeg" else "image/png"
    candidate_hint = format_candidates(candidates[:40]) if candidates else "(no usable candidates)"
    user_text = (
        f"Target: {target}\n"
        f"Screen resolution: {width}x{height}\n\n"
        f"Existing candidates, for negative context only:\n{candidate_hint}\n\n"
        "Locate the target on the raw screenshot. Return strict JSON only."
    )
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
                    {"type": "text", "text": user_text},
                ],
            },
        ],
        temperature=0.0,
    )
    return parse_json_object(response.choices[0].message.content or "")


def _bbox_from_point(value: Any, *, width: int, height: int) -> dict[str, int] | None:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        value = {"x": value[0], "y": value[1]}
    if not isinstance(value, dict):
        return None
    x_float = _finite_float(value.get("x"))
    y_float = _finite_float(value.get("y"))
    if x_float is None or y_float is None:
        return None
    if 0.0 <= x_float <= 1.5 and 0.0 <= y_float <= 1.5:
        x_float *= width
        y_float *= height
    x = int(round(x_float))
    y = int(round(y_float))
    half = POINT_BOX_SIZE // 2
    return _clamp_bbox(
        {"x1": x - half, "y1": y - half, "x2": x + half, "y2": y + half},
        width=width,
        height=height,
    )


def _clamp_bbox(bbox: dict[str, int], *, width: int, height: int) -> dict[str, int] | None:
    if width <= 0 or height <= 0:
        return None
    x1 = max(0, min(width - 1, int(bbox["x1"])))
    y1 = max(0, min(height - 1, int(bbox["y1"])))
    x2 = max(0, min(width - 1, int(bbox["x2"])))
    y2 = max(0, min(height - 1, int(bbox["y2"])))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if x2 <= x1 or y2 <= y1:
        return None
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def _bounded_float(value: Any, *, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(0.0, min(1.0, number))


def _finite_int(value: Any) -> int | None:
    number = _finite_float(value)
    if number is None:
        return None
    return int(round(number))


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _compact_payload(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        text = json.dumps(payload, ensure_ascii=False)
    except TypeError:
        return {}
    if len(text) <= 1000:
        return payload
    return {"truncated": text[:1000]}
