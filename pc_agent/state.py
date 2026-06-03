"""Screen state collection for the desktop agent.

The orchestrator should reason over one object: the current screen state.
This module owns the local calls needed to build that object so pc_agent.cloud
does not duplicate screenshot/UI tree/foreground/candidate plumbing in multiple
places.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .local_client import get_candidates, get_foreground_info, get_screenshot, get_ui_tree
from .policy import foreground_app_is_uia_opaque


@dataclass(frozen=True)
class ScreenState:
    image_b64: str
    width: int
    height: int
    fmt: str
    ui_elements: list[dict[str, Any]]
    foreground_info: dict[str, Any]
    candidates: list[dict[str, Any]]
    include_ocr: bool
    include_visual: bool


def capture_screen_state(
    *,
    include_ocr: bool,
    include_visual: bool,
    disable_visual: bool,
) -> ScreenState:
    image_b64, width, height, fmt = get_screenshot()
    ui_elements = get_ui_tree()
    foreground_info = get_foreground_info()
    final_include_visual = _effective_visual(include_visual, foreground_info, disable_visual)
    candidates = get_candidates(
        image_b64,
        width,
        height,
        ui_elements,
        include_ocr=include_ocr,
        include_omniparser=final_include_visual,
        foreground_info=foreground_info,
    )
    return ScreenState(
        image_b64=image_b64,
        width=width,
        height=height,
        fmt=fmt,
        ui_elements=ui_elements,
        foreground_info=foreground_info,
        candidates=candidates,
        include_ocr=include_ocr,
        include_visual=final_include_visual,
    )


def refresh_screen_state(
    previous: ScreenState,
    *,
    include_ocr: bool,
    include_visual: bool,
    disable_visual: bool,
) -> ScreenState:
    foreground_info = previous.foreground_info or get_foreground_info()
    final_include_visual = _effective_visual(include_visual, foreground_info, disable_visual)
    if previous.include_visual == final_include_visual and previous.include_ocr == include_ocr:
        return previous
    candidates = get_candidates(
        previous.image_b64,
        previous.width,
        previous.height,
        previous.ui_elements,
        include_ocr=include_ocr,
        include_omniparser=final_include_visual,
        foreground_info=foreground_info,
    )
    return ScreenState(
        image_b64=previous.image_b64,
        width=previous.width,
        height=previous.height,
        fmt=previous.fmt,
        ui_elements=previous.ui_elements,
        foreground_info=foreground_info,
        candidates=candidates,
        include_ocr=include_ocr,
        include_visual=final_include_visual,
    )


def _effective_visual(include_visual: bool, foreground_info: dict[str, Any] | None, disable_visual: bool) -> bool:
    if foreground_app_is_uia_opaque(foreground_info) and not disable_visual:
        return True
    return include_visual
