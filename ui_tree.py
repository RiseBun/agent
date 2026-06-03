from __future__ import annotations

import ctypes
from collections import deque
from typing import Any


MAX_ELEMENTS = 120
MAX_VISITED_PER_ROOT = 800

ACTIONABLE_ROLES = {
    "ButtonControl",
    "CalendarControl",
    "CheckBoxControl",
    "ComboBoxControl",
    "DataItemControl",
    "EditControl",
    "HyperlinkControl",
    "ListItemControl",
    "MenuItemControl",
    "RadioButtonControl",
    "ScrollBarControl",
    "SliderControl",
    "SplitButtonControl",
    "TabItemControl",
    "TextControl",
    "TreeItemControl",
}

STRUCTURAL_ROLES = {
    "CustomControl",
    "DocumentControl",
    "GroupControl",
    "PaneControl",
    "ScrollViewerControl",
    "SeparatorControl",
    "StatusBarControl",
    "TableControl",
    "ToolBarControl",
    "WindowControl",
}


def enumerate_ui_tree(limit: int = MAX_ELEMENTS) -> list[dict[str, Any]]:
    """Return visible UI Automation elements for the foreground window and taskbar."""
    auto = _load_uiautomation()
    roots = _root_controls(auto)
    elements: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int, int, int, str]] = set()

    # Keep taskbar candidates available even when the foreground window is noisy.
    foreground_limit = max(1, int(limit * 0.50)) if len(roots) > 1 else limit
    taskbar_limit = max(1, int(limit * 0.25)) if len(roots) > 2 else limit
    desktop_limit = max(1, int(limit * 0.25)) if len(roots) > 2 else limit

    for index, (source, root) in enumerate(roots):
        remaining = limit - len(elements)
        if remaining <= 0:
            break
        if index == 0 and len(roots) > 1:
            root_limit = min(remaining, foreground_limit)
        elif source == "taskbar" and len(roots) > 2:
            root_limit = min(remaining, taskbar_limit)
        elif source == "desktop" and len(roots) > 2:
            root_limit = min(remaining, desktop_limit)
        else:
            root_limit = remaining
        for item in _collect_from_root(root, source, root_limit):
            key = _element_key(item)
            if key in seen:
                continue
            seen.add(key)
            item["id"] = f"elem_{len(elements) + 1}"
            elements.append(item)
            if len(elements) >= limit:
                return elements

    return elements


def _load_uiautomation():
    try:
        import uiautomation as auto
    except ImportError as exc:
        raise RuntimeError("uiautomation is not installed. Run: .\\.conda-env\\python.exe -m pip install uiautomation") from exc
    return auto


def _root_controls(auto: Any) -> list[tuple[str, Any]]:
    roots: list[tuple[str, Any]] = []
    foreground_hwnd = _safe(lambda: ctypes.windll.user32.GetForegroundWindow(), 0)
    if foreground_hwnd:
        foreground = _safe(lambda: auto.ControlFromHandle(foreground_hwnd))
        if foreground is not None:
            roots.append(("foreground", foreground))

    taskbar_hwnd = _safe(lambda: ctypes.windll.user32.FindWindowW("Shell_TrayWnd", None), 0)
    if taskbar_hwnd and taskbar_hwnd != foreground_hwnd:
        taskbar = _safe(lambda: auto.ControlFromHandle(taskbar_hwnd))
        if taskbar is not None:
            roots.append(("taskbar", taskbar))

    desktop = _safe(lambda: auto.GetRootControl())
    if desktop is not None:
        roots.append(("desktop", desktop))

    return roots


def _collect_from_root(root: Any, source: str, limit: int) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    queue: deque[Any] = deque([root])
    visited = 0

    while queue and len(collected) < limit and visited < MAX_VISITED_PER_ROOT:
        control = queue.popleft()
        visited += 1

        item = _control_to_element(control, source)
        if item is not None:
            collected.append(item)

        if not _should_descend(control, source):
            continue

        children = _safe(lambda: control.GetChildren(), []) or []
        for child in children:
            queue.append(child)

    return collected


def _should_descend(control: Any, source: str) -> bool:
    if source != "desktop":
        return True

    role = _safe(lambda: control.ControlTypeName, "") or ""
    name = _clean_name(_safe(lambda: control.Name, "") or "")

    # The desktop root is useful for top-level windows and desktop shortcuts, but
    # recursively enumerating every open app pollutes unrelated tasks.
    if role == "WindowControl":
        return False
    if role in {"PaneControl", "GroupControl", "ToolBarControl"}:
        return True
    if role == "ListControl" and name in {"桌面", "Desktop"}:
        return True
    return False


def _control_to_element(control: Any, source: str) -> dict[str, Any] | None:
    name = _clean_name(_safe(lambda: control.Name, "") or "")
    role = _safe(lambda: control.ControlTypeName, "") or ""
    is_offscreen = bool(_safe(lambda: control.IsOffscreen, False))
    if is_offscreen:
        return None

    rect = _safe(lambda: control.BoundingRectangle)
    bbox = _rect_to_bbox(rect)
    if not _valid_bbox(bbox):
        return None

    if not _keep_element(name, role):
        return None

    x1, y1, x2, y2 = bbox
    return {
        "id": "",
        "name": name,
        "role": role,
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "center": {"x": (x1 + x2) // 2, "y": (y1 + y2) // 2},
        "enabled": bool(_safe(lambda: control.IsEnabled, True)),
        "source": source,
    }


def _keep_element(name: str, role: str) -> bool:
    if role in ACTIONABLE_ROLES:
        return True
    if name and role not in STRUCTURAL_ROLES:
        return True
    if name and role in {"WindowControl", "ToolBarControl"}:
        return True
    return False


def _rect_to_bbox(rect: Any) -> tuple[int, int, int, int] | None:
    if rect is None:
        return None

    values: list[Any] | None = None
    for attrs in (("left", "top", "right", "bottom"), ("Left", "Top", "Right", "Bottom")):
        if all(hasattr(rect, attr) for attr in attrs):
            values = [getattr(rect, attr) for attr in attrs]
            break

    if values is None:
        try:
            values = list(rect)
        except TypeError:
            values = None

    if values is None or len(values) < 4:
        return None

    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in values[:4])
    except (TypeError, ValueError):
        return None

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def _valid_bbox(bbox: tuple[int, int, int, int] | None) -> bool:
    if bbox is None:
        return False
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return False
    if x2 - x1 < 2 or y2 - y1 < 2:
        return False

    screen = _primary_screen_bbox()
    sx1, sy1, sx2, sy2 = screen
    return x1 >= sx1 and y1 >= sy1 and x2 <= sx2 and y2 <= sy2


def _primary_screen_bbox() -> tuple[int, int, int, int]:
    width = _safe(lambda: ctypes.windll.user32.GetSystemMetrics(0), 0) or 0
    height = _safe(lambda: ctypes.windll.user32.GetSystemMetrics(1), 0) or 0
    return 0, 0, int(width), int(height)


def _element_key(item: dict[str, Any]) -> tuple[str, int, int, int, int, str]:
    bbox = item["bbox"]
    return (
        item.get("role", ""),
        bbox["x1"],
        bbox["y1"],
        bbox["x2"],
        bbox["y2"],
        item.get("name", ""),
    )


def _clean_name(name: str) -> str:
    name = " ".join(str(name).split())
    return name[:120]


def _safe(func, default=None):
    try:
        return func()
    except Exception:
        return default
