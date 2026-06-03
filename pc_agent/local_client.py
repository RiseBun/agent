"""HTTP client for the local executor service exposed by pc_agent.local."""
from __future__ import annotations

import os
from typing import Any

import httpx
from dotenv import load_dotenv

from .actions import validate_action
from .candidates import build_candidates


load_dotenv()

LOCAL_URL = os.getenv("LOCAL_URL", "http://127.0.0.1:8765")

_http_client = httpx.Client(trust_env=False)


def check_health() -> dict[str, Any]:
    response = _http_client.get(f"{LOCAL_URL}/health", timeout=3.0)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("/health returned invalid payload")
    if payload.get("status") != "ok":
        raise RuntimeError(f"local executor unhealthy: {payload}")
    return payload


def get_screenshot() -> tuple[str, int, int, str]:
    response = _http_client.get(f"{LOCAL_URL}/screenshot", timeout=15.0)
    response.raise_for_status()
    payload = response.json()
    return payload["image_b64"], payload["width"], payload["height"], payload.get("format", "jpeg")


def get_ui_tree() -> list[dict[str, Any]]:
    response = _http_client.get(f"{LOCAL_URL}/ui_tree", timeout=25.0)
    response.raise_for_status()
    payload = response.json()
    elements = payload.get("elements", [])
    if not isinstance(elements, list):
        raise ValueError("/ui_tree returned invalid elements")
    return elements


def get_foreground_info() -> dict[str, Any]:
    try:
        response = _http_client.get(f"{LOCAL_URL}/foreground", timeout=5.0)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {"available": False}


def get_candidates(
    image_b64: str,
    width: int,
    height: int,
    ui_elements: list[dict[str, Any]],
    *,
    include_ocr: bool = True,
    include_omniparser: bool = False,
    foreground_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    foreground_rect = None
    taskbar_rect = None
    if foreground_info and foreground_info.get("available"):
        rect = foreground_info.get("rect")
        if isinstance(rect, dict):
            foreground_rect = rect
        tb = foreground_info.get("taskbar_rect")
        if isinstance(tb, dict):
            taskbar_rect = tb
    return build_candidates(
        ui_elements=ui_elements,
        image_b64=image_b64,
        width=width,
        height=height,
        include_ocr=include_ocr,
        include_omniparser=include_omniparser,
        foreground_rect=foreground_rect,
        taskbar_rect=taskbar_rect,
    )["candidates"]


def execute(action: dict[str, Any]) -> None:
    validate_action(action)
    response = _http_client.post(f"{LOCAL_URL}/act", json=action, timeout=30.0)
    response.raise_for_status()
