"""Debug helpers: annotated screenshots for offline inspection."""
from __future__ import annotations

import base64
import io
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from agent_policy import short_text


def save_ui_debug_image(
    image_b64: str,
    candidates: list[dict[str, Any]],
    output_dir: str = "debug_observations",
) -> str:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = _load_debug_font()

    for item in candidates:
        bbox = item.get("bbox") or {}
        try:
            x1, y1, x2, y2 = (int(bbox[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            continue
        color = candidate_color(item)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = f"{item.get('id')} {item.get('text') or item.get('role') or ''}".strip()
        label = short_text(label, 40)
        text_bbox = draw.textbbox((x1, y1), label, font=font)
        label_h = text_bbox[3] - text_bbox[1] + 4
        label_w = text_bbox[2] - text_bbox[0] + 6
        top = max(0, y1 - label_h)
        draw.rectangle((x1, top, x1 + label_w, top + label_h), fill=color)
        draw.text((x1 + 3, top + 2), label, fill=(0, 0, 0), font=font)

    path = out_dir / f"debug_candidates_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    image.save(path, format="JPEG", quality=90)
    return str(path.resolve())


def candidate_color(item: dict[str, Any]) -> tuple[int, int, int]:
    source = item.get("source")
    if source == "uia":
        return (0, 180, 255)
    if source == "ocr":
        return (90, 220, 90)
    if source == "omniparser":
        return (255, 165, 0)
    return (220, 120, 255)


def _load_debug_font() -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", 13)
    except Exception:
        return ImageFont.load_default()
