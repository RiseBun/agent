from __future__ import annotations

import base64
import io
import os
from typing import Any

import httpx
from dotenv import load_dotenv
from PIL import Image


load_dotenv()

MAX_CANDIDATES = int(os.getenv("MAX_CANDIDATES", "160"))
ENABLE_OCR = os.getenv("ENABLE_OCR", "1") != "0"
ENABLE_OMNIPARSER = os.getenv("ENABLE_OMNIPARSER", "1") != "0"
OMNIPARSER_URL = os.getenv("OMNIPARSER_URL", "").strip()
OMNIPARSER_TIMEOUT = float(os.getenv("OMNIPARSER_TIMEOUT", "45"))
OCR_ENGINE = os.getenv("OCR_ENGINE", "auto").strip().lower()
OCR_LANGS = [part.strip() for part in os.getenv("OCR_LANGS", "ch_sim,en").split(",") if part.strip()]
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "").strip()
TESSDATA_PREFIX = os.getenv("TESSDATA_PREFIX", "").strip()
OCR_MIN_CONFIDENCE = float(os.getenv("OCR_MIN_CONFIDENCE", "35"))
OCR_TIMEOUT = float(os.getenv("OCR_TIMEOUT", "3"))
_EASYOCR_READER = None


def build_candidates(
    *,
    ui_elements: list[dict[str, Any]],
    image_b64: str | None = None,
    width: int | None = None,
    height: int | None = None,
    include_diagnostics: bool = False,
    include_ocr: bool | None = None,
    include_omniparser: bool | None = None,
    foreground_rect: dict[str, int] | None = None,
    taskbar_rect: dict[str, int] | None = None,
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    diagnostics: list[dict[str, str]] = []
    use_ocr = ENABLE_OCR if include_ocr is None else include_ocr
    use_omniparser = ENABLE_OMNIPARSER if include_omniparser is None else include_omniparser

    uia = uia_candidates(ui_elements)
    candidates.extend(uia)
    diagnostics.append({"source": "uia", "status": "ok", "reason": f"{len(uia)} candidates"})

    if image_b64 and use_ocr:
        try:
            ocr = ocr_candidates(image_b64)
            ocr_aggregated = aggregate_ocr_lines(ocr)
            candidates.extend(ocr_aggregated)
            diagnostics.append({"source": "ocr", "status": "ok", "reason": f"{len(ocr)} → {len(ocr_aggregated)} via {OCR_ENGINE}"})
        except Exception as exc:
            diagnostics.append({"source": "ocr", "status": "unavailable", "reason": str(exc)})
    elif not use_ocr:
        diagnostics.append({"source": "ocr", "status": "disabled", "reason": "ENABLE_OCR=0"})

    if image_b64 and use_omniparser and OMNIPARSER_URL:
        try:
            omni = omniparser_candidates(image_b64, width, height)
            candidates.extend(omni)
            diagnostics.append({"source": "omniparser", "status": "ok", "reason": f"{len(omni)} candidates"})
        except Exception as exc:
            diagnostics.append({"source": "omniparser", "status": "unavailable", "reason": str(exc)})
    elif use_omniparser:
        diagnostics.append({"source": "omniparser", "status": "disabled", "reason": "OMNIPARSER_URL is not set"})
    else:
        diagnostics.append({"source": "omniparser", "status": "disabled", "reason": "not requested for this step"})

    fused = fuse_candidates(candidates, limit=MAX_CANDIDATES)
    diagnostics.append({"source": "fusion", "status": "ok", "reason": f"{len(candidates)} raw -> {len(fused)} fused"})
    assign_geometric_scope(fused, foreground_rect=foreground_rect, taskbar_rect=taskbar_rect)
    payload: dict[str, Any] = {"candidates": assign_candidate_ids(fused)}
    if include_diagnostics:
        payload["diagnostics"] = diagnostics
    return payload


def assign_geometric_scope(
    candidates: list[dict[str, Any]],
    *,
    foreground_rect: dict[str, int] | None,
    taskbar_rect: dict[str, int] | None,
) -> None:
    for item in candidates:
        scope = _geometric_scope(item, foreground_rect=foreground_rect, taskbar_rect=taskbar_rect)
        if scope:
            item["scope"] = scope


def _geometric_scope(
    item: dict[str, Any],
    *,
    foreground_rect: dict[str, int] | None,
    taskbar_rect: dict[str, int] | None,
) -> str:
    center = item.get("center") or {}
    cx = center.get("x")
    cy = center.get("y")
    if not isinstance(cx, int) or not isinstance(cy, int):
        bbox = item.get("bbox") or {}
        if not is_valid_bbox(bbox):
            return _fallback_scope(item)
        cx = (bbox["x1"] + bbox["x2"]) // 2
        cy = (bbox["y1"] + bbox["y2"]) // 2
    if taskbar_rect and _point_in_rect(cx, cy, taskbar_rect):
        return "taskbar"
    if foreground_rect and _point_in_rect(cx, cy, foreground_rect):
        return "foreground"
    if foreground_rect or taskbar_rect:
        return "desktop"
    return _fallback_scope(item)


def _fallback_scope(item: dict[str, Any]) -> str:
    raw = item.get("raw")
    if isinstance(raw, dict):
        source = raw.get("source")
        if isinstance(source, str) and source:
            return source
    return ""


def _point_in_rect(x: int, y: int, rect: dict[str, int]) -> bool:
    left = rect.get("left")
    top = rect.get("top")
    right = rect.get("right")
    bottom = rect.get("bottom")
    if None in (left, top, right, bottom):
        return False
    return left <= x <= right and top <= y <= bottom


def uia_candidates(ui_elements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in ui_elements:
        bbox = normalize_bbox(item.get("bbox"))
        if bbox is None:
            continue
        result.append(
            {
                "id": "",
                "source": "uia",
                "source_id": item.get("id", ""),
                "role": normalize_uia_role(item.get("role", "")),
                "text": item.get("name", ""),
                "bbox": bbox,
                "center": center_from_bbox(bbox),
                "enabled": bool(item.get("enabled", True)),
                "confidence": 1.0,
                "raw_role": item.get("role", ""),
                "raw": item,
            }
        )
    return result


def ocr_candidates(image_b64: str) -> list[dict[str, Any]]:
    errors: list[str] = []
    engines = [OCR_ENGINE] if OCR_ENGINE in {"tesseract", "easyocr"} else ["tesseract", "easyocr"]
    for engine in engines:
        try:
            if engine == "tesseract":
                return ocr_candidates_tesseract(image_b64)
            if engine == "easyocr":
                return ocr_candidates_easyocr(image_b64)
        except Exception as exc:
            errors.append(f"{engine}: {exc}")
    raise RuntimeError("OCR unavailable: " + "; ".join(errors))


def ocr_candidates_tesseract(image_b64: str) -> list[dict[str, Any]]:
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError("pytesseract is not installed; set ENABLE_OCR=0 or install pytesseract plus the Tesseract OCR engine") from exc

    if TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    if TESSDATA_PREFIX:
        os.environ["TESSDATA_PREFIX"] = TESSDATA_PREFIX
    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:
        raise RuntimeError("Tesseract OCR engine is not installed or not in PATH. Set TESSERACT_CMD or install Tesseract.") from exc

    image = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
    language = "+".join(OCR_LANGS) or "eng"
    data = pytesseract.image_to_data(image, lang=language, output_type=pytesseract.Output.DICT, timeout=OCR_TIMEOUT)
    result: list[dict[str, Any]] = []

    for index, text in enumerate(data.get("text", [])):
        text = " ".join(str(text).split())
        if not text:
            continue
        try:
            conf = float(data["conf"][index])
            x = int(data["left"][index])
            y = int(data["top"][index])
            w = int(data["width"][index])
            h = int(data["height"][index])
        except (KeyError, TypeError, ValueError):
            continue
        if conf < OCR_MIN_CONFIDENCE or w <= 1 or h <= 1:
            continue
        bbox = {"x1": x, "y1": y, "x2": x + w, "y2": y + h}
        result.append(
            {
                "id": "",
                "source": "ocr",
                "source_id": f"ocr_{index}",
                "role": "text",
                "text": text[:120],
                "bbox": bbox,
                "center": center_from_bbox(bbox),
                "enabled": True,
                "confidence": max(0.0, min(1.0, conf / 100.0)),
                "raw_role": "ocr_text",
                "engine": "tesseract",
            }
        )

    return result


def ocr_candidates_easyocr(image_b64: str) -> list[dict[str, Any]]:
    try:
        import easyocr
    except ImportError as exc:
        raise RuntimeError("easyocr is not installed; install OmniParser requirements or set OCR_ENGINE=tesseract") from exc

    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        _EASYOCR_READER = easyocr.Reader(OCR_LANGS or ["en"], gpu=False)

    image = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
    results = _EASYOCR_READER.readtext(image)
    candidates: list[dict[str, Any]] = []
    for index, item in enumerate(results):
        try:
            points, text, conf = item
            xs = [int(round(point[0])) for point in points]
            ys = [int(round(point[1])) for point in points]
        except Exception:
            continue
        text = " ".join(str(text).split())
        if not text or float(conf) * 100 < OCR_MIN_CONFIDENCE:
            continue
        bbox = {"x1": min(xs), "y1": min(ys), "x2": max(xs), "y2": max(ys)}
        if not is_valid_bbox(bbox):
            continue
        candidates.append(
            {
                "id": "",
                "source": "ocr",
                "source_id": f"easyocr_{index}",
                "role": "text",
                "text": text[:120],
                "bbox": bbox,
                "center": center_from_bbox(bbox),
                "enabled": True,
                "confidence": max(0.0, min(1.0, float(conf))),
                "raw_role": "ocr_text",
                "engine": "easyocr",
            }
        )
    return candidates


def aggregate_ocr_lines(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge adjacent same-line OCR fragments aggressively for CJK.

    CJK text has no spaces, so Tesseract often splits "文件传输助手"
    into individual characters. We aggressively merge adjacent fragments:
    - Same line + small gap → single word
    - For multi-char names like "文件传输助手", the user expects
      ONE merged candidate, not 6 separate "文" "件" "传" candidates.
    """
    valid = [c for c in items if is_valid_candidate(c) and c.get("text")]
    if len(valid) <= 1:
        return items
    sorted_items = sorted(valid, key=lambda c: ((c["bbox"]["y1"] + c["bbox"]["y2"]) // 2, c["bbox"]["x1"]))
    lines: list[list[dict[str, Any]]] = []
    for item in sorted_items:
        item_h = item["bbox"]["y2"] - item["bbox"]["y1"]
        item_yc = (item["bbox"]["y1"] + item["bbox"]["y2"]) // 2
        placed = False
        for line in lines:
            ref = line[-1]
            ref_h = ref["bbox"]["y2"] - ref["bbox"]["y1"]
            ref_yc = (ref["bbox"]["y1"] + ref["bbox"]["y2"]) // 2
            avg_h = (item_h + ref_h) // 2
            if avg_h > 0 and abs(item_yc - ref_yc) < avg_h * 0.5:
                line.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])
    merged: list[dict[str, Any]] = []
    for line in lines:
        if len(line) == 1:
            merged.append(line[0])
            continue
        line.sort(key=lambda c: c["bbox"]["x1"])
        group: list[dict[str, Any]] = [line[0]]
        for item in line[1:]:
            prev = group[-1]
            gap = item["bbox"]["x1"] - prev["bbox"]["x2"]
            avg_h = ((prev["bbox"]["y2"] - prev["bbox"]["y1"]) + (item["bbox"]["y2"] - item["bbox"]["y1"])) // 2

            # Aggressive merge: accept ANY gap for CJK-like scripts (tightly packed)
            # Only reject if there's clear spacing (> 1.5x character width gap)
            max_gap = max(avg_h // 3, 6)  # Even looser threshold now
            if gap < max_gap:
                group.append(item)
            else:
                merged.append(group[0] if len(group) == 1 else _merge_ocr_group(group))
                group = [item]
        merged.append(group[0] if len(group) == 1 else _merge_ocr_group(group))
    return merged


def _merge_ocr_group(group: list[dict[str, Any]]) -> dict[str, Any]:
    parts: list[str] = []
    for index, c in enumerate(group):
        text = str(c.get("text", ""))
        if index > 0:
            prev = group[index - 1]
            gap = c["bbox"]["x1"] - prev["bbox"]["x2"]
            avg_h = ((prev["bbox"]["y2"] - prev["bbox"]["y1"]) + (c["bbox"]["y2"] - c["bbox"]["y1"])) // 2
            if gap > max(avg_h // 5, 2):
                parts.append(" ")
        parts.append(text)
    text = "".join(parts)[:120]
    x1 = min(c["bbox"]["x1"] for c in group)
    y1 = min(c["bbox"]["y1"] for c in group)
    x2 = max(c["bbox"]["x2"] for c in group)
    y2 = max(c["bbox"]["y2"] for c in group)
    bbox = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    return {
        "id": "",
        "source": "ocr",
        "source_id": f"ocr_merged_{len(group)}_{group[0].get('source_id', '')}",
        "role": "text",
        "text": text,
        "bbox": bbox,
        "center": center_from_bbox(bbox),
        "enabled": True,
        "confidence": max(float(c.get("confidence", 0.0)) for c in group),
        "raw_role": "ocr_text",
        "engine": group[0].get("engine", "tesseract"),
    }


def omniparser_candidates(image_b64: str, width: int | None, height: int | None) -> list[dict[str, Any]]:
    response = httpx.post(
        omniparser_endpoint(),
        json={"base64_image": image_b64},
        timeout=OMNIPARSER_TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    raw_items = (
        payload.get("parsed_content_list")
        or payload.get("candidates")
        or payload.get("elements")
        or payload.get("parsed")
        or []
    )
    if not isinstance(raw_items, list):
        raise ValueError("OmniParser response must contain a candidates/elements list")

    result: list[dict[str, Any]] = []
    for index, item in enumerate(raw_items):
        if not isinstance(item, dict):
            continue
        bbox = normalize_bbox(item.get("bbox") or item.get("box"), width=width, height=height)
        if bbox is None:
            continue
        role = normalize_omniparser_role(item)
        text = item.get("text") or item.get("label") or item.get("name") or item.get("content") or ""
        confidence = item.get("confidence", item.get("score", 0.75))
        if confidence is None:
            confidence = item.get("conf", 0.75)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.75
        result.append(
            {
                "id": "",
                "source": "omniparser",
                "source_id": str(item.get("id") or f"op_{index}"),
                "role": role,
                "text": str(text)[:120],
                "bbox": bbox,
                "center": center_from_bbox(bbox),
                "enabled": True,
                "confidence": max(0.0, min(1.0, confidence)),
                "raw_role": str(item.get("type") or item.get("role") or "visual"),
                "interactive": bool(item.get("interactivity", role != "text")),
                "raw": item,
            }
        )

    return result


def omniparser_endpoint() -> str:
    url = OMNIPARSER_URL.rstrip("/")
    if not url:
        return url
    if url.endswith("/parse"):
        return url + "/"
    if not url.endswith("/parse/"):
        return url + "/parse/"
    return url


def fuse_candidates(candidates: list[dict[str, Any]], *, limit: int) -> list[dict[str, Any]]:
    candidates = attach_text_to_visual_candidates(candidates)
    ordered = sorted(candidates, key=candidate_rank)
    kept: list[dict[str, Any]] = []

    for item in ordered:
        if not is_valid_candidate(item):
            continue
        duplicate = next((existing for existing in kept if is_duplicate(item, existing)), None)
        if duplicate is not None:
            merge_candidate(duplicate, item)
            continue
        kept.append(item)
        if len(kept) >= limit:
            break

    return kept


def assign_candidate_ids(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for index, item in enumerate(candidates, start=1):
        item["id"] = f"cand_{index}"
    return candidates


def candidate_rank(item: dict[str, Any]) -> tuple[int, int, float]:
    source_rank = {"uia": 0, "omniparser": 1, "ocr": 2}.get(str(item.get("source")), 9)
    role_rank = {
        "button": 0,
        "input": 0,
        "menu_item": 1,
        "list_item": 1,
        "tab": 1,
        "link": 1,
        "checkbox": 1,
        "app_icon": 2,
        "text": 3,
        "window": 4,
        "container": 5,
    }.get(str(item.get("role")), 6)
    return source_rank, role_rank, -float(item.get("confidence", 0.0))


def is_duplicate(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if normalize_text(a.get("text")) and normalize_text(a.get("text")) == normalize_text(b.get("text")):
        return iou(a["bbox"], b["bbox"]) > 0.65
    return iou(a["bbox"], b["bbox"]) > 0.82


def merge_candidate(target: dict[str, Any], source: dict[str, Any]) -> None:
    sources = set(target.get("sources", [target.get("source", "")]))
    sources.add(str(source.get("source", "")))
    target["sources"] = sorted(s for s in sources if s)
    if not target.get("text") and source.get("text"):
        target["text"] = source["text"]
    if source.get("text"):
        related = set(target.get("related_text", []))
        related.add(str(source["text"]))
        target["related_text"] = sorted(related)
    target["confidence"] = max(float(target.get("confidence", 0.0)), float(source.get("confidence", 0.0)))


def attach_text_to_visual_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    text_items = [
        item
        for item in candidates
        if item.get("role") == "text" and item.get("text") and is_valid_candidate(item)
    ]
    visual_items = [
        item
        for item in candidates
        if item.get("role") in {"button", "input", "list_item", "menu_item", "tab", "checkbox", "link", "visual", "app_icon"}
        and is_valid_candidate(item)
    ]

    for visual in visual_items:
        related: list[str] = list(visual.get("related_text", []))
        for text_item in text_items:
            if text_item is visual:
                continue
            if bbox_inside(text_item["bbox"], visual["bbox"]) or center_inside(text_item["center"], visual["bbox"]):
                text = str(text_item.get("text") or "").strip()
                if text and text not in related:
                    related.append(text)
        if related:
            visual["related_text"] = related[:8]
            if not visual.get("text"):
                visual["text"] = " ".join(related[:3])[:120]

    return candidates


def is_valid_candidate(item: dict[str, Any]) -> bool:
    bbox = item.get("bbox")
    return isinstance(bbox, dict) and is_valid_bbox(bbox)


def is_valid_bbox(bbox: dict[str, Any]) -> bool:
    return bbox.get("x2", 0) > bbox.get("x1", 0) and bbox.get("y2", 0) > bbox.get("y1", 0)


def normalize_bbox(value: Any, *, width: int | None = None, height: int | None = None) -> dict[str, int] | None:
    if isinstance(value, dict):
        keys = ("x1", "y1", "x2", "y2")
        if all(k in value for k in keys):
            try:
                x1, y1, x2, y2 = (int(round(float(value[k]))) for k in keys)
            except (TypeError, ValueError):
                return None
            return _ordered_bbox(x1, y1, x2, y2)
    if isinstance(value, (list, tuple)) and len(value) >= 4:
        try:
            raw = [float(v) for v in value[:4]]
        except (TypeError, ValueError):
            return None
        if width and height and all(0.0 <= v <= 1.5 for v in raw):
            raw = [raw[0] * width, raw[1] * height, raw[2] * width, raw[3] * height]
        x1, y1, x2, y2 = (int(round(v)) for v in raw)
        return _ordered_bbox(x1, y1, x2, y2)
    return None


def _ordered_bbox(x1: int, y1: int, x2: int, y2: int) -> dict[str, int] | None:
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if x2 <= x1 or y2 <= y1:
        return None
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


def center_from_bbox(bbox: dict[str, int]) -> dict[str, int]:
    return {"x": (bbox["x1"] + bbox["x2"]) // 2, "y": (bbox["y1"] + bbox["y2"]) // 2}


def normalize_uia_role(role: str) -> str:
    mapping = {
        "ButtonControl": "button",
        "SplitButtonControl": "button",
        "EditControl": "input",
        "DocumentControl": "input",
        "ListItemControl": "list_item",
        "DataItemControl": "list_item",
        "MenuItemControl": "menu_item",
        "TabItemControl": "tab",
        "HyperlinkControl": "link",
        "CheckBoxControl": "checkbox",
        "RadioButtonControl": "checkbox",
        "ComboBoxControl": "input",
        "TreeItemControl": "list_item",
        "TextControl": "text",
        "WindowControl": "window",
        "PaneControl": "container",
        "GroupControl": "container",
        "ToolBarControl": "container",
    }
    return mapping.get(role, "other")


def normalize_visual_role(role: str) -> str:
    role = role.lower()
    if "button" in role or role in {"icon", "clickable"}:
        return "button"
    if "input" in role or "textbox" in role or "edit" in role:
        return "input"
    if "text" in role or "label" in role:
        return "text"
    if "list" in role or "item" in role:
        return "list_item"
    if "checkbox" in role:
        return "checkbox"
    return "visual"


def normalize_omniparser_role(item: dict[str, Any]) -> str:
    role = str(item.get("role") or item.get("type") or "").lower()
    source = str(item.get("source") or "").lower()
    interactive = bool(item.get("interactivity", False))
    content = str(item.get("content") or item.get("text") or item.get("label") or "")
    if role == "text" or "ocr" in source:
        return "text" if not interactive else "button"
    if role == "icon":
        if interactive:
            return "button"
        return "visual"
    if content and interactive:
        return "button"
    return normalize_visual_role(role or "visual")


def bbox_inside(inner: dict[str, int], outer: dict[str, int], *, tolerance: int = 3) -> bool:
    return (
        inner["x1"] >= outer["x1"] - tolerance
        and inner["y1"] >= outer["y1"] - tolerance
        and inner["x2"] <= outer["x2"] + tolerance
        and inner["y2"] <= outer["y2"] + tolerance
    )


def center_inside(center: dict[str, int], bbox: dict[str, int]) -> bool:
    return bbox["x1"] <= center["x"] <= bbox["x2"] and bbox["y1"] <= center["y"] <= bbox["y2"]


def normalize_text(value: Any) -> str:
    return "".join(str(value or "").lower().split())


def iou(a: dict[str, int], b: dict[str, int]) -> float:
    ax1, ay1, ax2, ay2 = a["x1"], a["y1"], a["x2"], a["y2"]
    bx1, by1, bx2, by2 = b["x1"], b["y1"], b["x2"], b["y2"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0
