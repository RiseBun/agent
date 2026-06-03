r"""Unit tests for A+C changes: geometric scope + opaque detection.

Run: .\.conda-env\python.exe tests\test_ac.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


PASSED: list[str] = []
FAILED: list[tuple[str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        PASSED.append(name)
        print(f"  PASS  {name}")
    else:
        FAILED.append((name, detail))
        print(f"  FAIL  {name}  {detail}")


def section(title: str) -> None:
    print(f"\n[{title}]")


def main() -> int:
    from pc_agent.candidates import assign_geometric_scope, _geometric_scope, _point_in_rect
    from pc_agent.policy import (
        candidate_scope,
        candidates_for_planning,
        foreground_app_is_uia_opaque,
        requested_app_is_foreground,
        REQUESTED_APP_PROCESSES,
        UIA_OPAQUE_PROCESSES,
    )

    fg_rect = {"left": 100, "top": 100, "right": 900, "bottom": 700}
    tb_rect = {"left": 0, "top": 1040, "right": 1920, "bottom": 1080}

    section("_point_in_rect")
    check("center inside fg", _point_in_rect(500, 400, fg_rect))
    check("on fg edge (inclusive)", _point_in_rect(100, 100, fg_rect))
    check("just outside fg", not _point_in_rect(50, 50, fg_rect))
    check("inside taskbar", _point_in_rect(960, 1060, tb_rect))
    check("missing key returns False", not _point_in_rect(0, 0, {"left": 0}))

    section("_geometric_scope")
    inside_fg = {"center": {"x": 500, "y": 400}}
    on_taskbar = {"center": {"x": 200, "y": 1060}}
    on_desktop = {"center": {"x": 50, "y": 50}}
    no_center_uia = {"raw": {"source": "foreground"}}

    check(
        "OCR center inside fg → foreground",
        _geometric_scope(inside_fg, foreground_rect=fg_rect, taskbar_rect=tb_rect) == "foreground",
    )
    check(
        "OCR on taskbar → taskbar (taskbar wins over fg)",
        _geometric_scope(on_taskbar, foreground_rect=fg_rect, taskbar_rect=tb_rect) == "taskbar",
    )
    check(
        "OCR off all rects → desktop",
        _geometric_scope(on_desktop, foreground_rect=fg_rect, taskbar_rect=tb_rect) == "desktop",
    )
    check(
        "no rects → fallback to raw.source",
        _geometric_scope(no_center_uia, foreground_rect=None, taskbar_rect=None) == "foreground",
    )
    check(
        "no rects, no raw → empty",
        _geometric_scope({}, foreground_rect=None, taskbar_rect=None) == "",
    )

    section("assign_geometric_scope mutates list")
    items = [
        {"id": "c1", "source": "ocr", "center": {"x": 500, "y": 400}, "bbox": {"x1": 490, "y1": 390, "x2": 510, "y2": 410}},
        {"id": "c2", "source": "ocr", "center": {"x": 200, "y": 1060}, "bbox": {"x1": 190, "y1": 1050, "x2": 210, "y2": 1070}},
        {"id": "c3", "source": "ocr", "center": {"x": 50, "y": 50}, "bbox": {"x1": 40, "y1": 40, "x2": 60, "y2": 60}},
    ]
    assign_geometric_scope(items, foreground_rect=fg_rect, taskbar_rect=tb_rect)
    check("c1 OCR scope=foreground", items[0].get("scope") == "foreground")
    check("c2 OCR scope=taskbar", items[1].get("scope") == "taskbar")
    check("c3 OCR scope=desktop", items[2].get("scope") == "desktop")

    section("candidate_scope priority")
    cand_top_scope = {"scope": "foreground", "raw": {"source": "desktop"}}
    cand_only_raw = {"raw": {"source": "taskbar"}}
    cand_neither = {}
    check("top-level scope wins over raw.source", candidate_scope(cand_top_scope) == "foreground")
    check("falls back to raw.source", candidate_scope(cand_only_raw) == "taskbar")
    check("nothing → empty", candidate_scope(cand_neither) == "")

    section("foreground_app_is_uia_opaque")
    check("None → False", not foreground_app_is_uia_opaque(None))
    check("unavailable → False", not foreground_app_is_uia_opaque({"available": False}))
    check(
        "WeChat.exe → True",
        foreground_app_is_uia_opaque({"available": True, "process_name": "WeChat.exe"}),
    )
    check(
        "weixin.exe lowercase → True",
        foreground_app_is_uia_opaque({"available": True, "process_name": "weixin.exe"}),
    )
    check(
        "notepad.exe → False",
        not foreground_app_is_uia_opaque({"available": True, "process_name": "notepad.exe"}),
    )
    check(
        "feishu.exe → True",
        foreground_app_is_uia_opaque({"available": True, "process_name": "feishu.exe"}),
    )
    check("opaque set non-empty", len(UIA_OPAQUE_PROCESSES) >= 5)

    section("requested_app_is_foreground via process name")
    fg_wechat = {"available": True, "process_name": "WeChat.exe"}
    fg_notepad = {"available": True, "process_name": "notepad.exe"}
    fg_powershell = {"available": True, "process_name": "powershell.exe"}

    check(
        "task=打开微信 + fg=WeChat.exe → True",
        requested_app_is_foreground("打开微信", [], None, fg_wechat),
    )
    check(
        "task=打开微信 + fg=PowerShell → False",
        not requested_app_is_foreground("打开微信", [], None, fg_powershell),
    )
    check(
        "task=打开记事本 + fg=notepad.exe → True",
        requested_app_is_foreground("打开记事本", [], None, fg_notepad),
    )
    check(
        "task=打开记事本 + fg=WeChat.exe → False",
        not requested_app_is_foreground("打开记事本", [], None, fg_wechat),
    )
    check(
        "ASCII substring match: task=open chrome + fg=chrome.exe → True",
        requested_app_is_foreground("open chrome", [], None, {"available": True, "process_name": "chrome.exe"}),
    )
    check(
        "no foreground_info → falls back, no candidates → False",
        not requested_app_is_foreground("打开微信", [], None, None),
    )
    # process map covers the apps we care about
    check("微信 mapped", "wechat.exe" in REQUESTED_APP_PROCESSES.get("微信", set()))
    check("飞书 mapped", "feishu.exe" in REQUESTED_APP_PROCESSES.get("飞书", set()))
    check("记事本 mapped", "notepad.exe" in REQUESTED_APP_PROCESSES.get("记事本", set()))

    section("end-to-end: candidates_for_planning rejects taskbar/desktop OCR when WeChat is fg")
    # Simulate the real failure mode the user described
    candidates = [
        # OCR text inside WeChat window (should pass)
        {
            "id": "cand_1", "source": "ocr", "role": "text", "text": "张三",
            "center": {"x": 400, "y": 300},
            "bbox": {"x1": 380, "y1": 290, "x2": 420, "y2": 310},
            "enabled": True, "confidence": 0.9, "scope": "foreground",
        },
        # OCR text on taskbar (should be rejected)
        {
            "id": "cand_2", "source": "ocr", "role": "text", "text": "PowerShell",
            "center": {"x": 1500, "y": 1060},
            "bbox": {"x1": 1480, "y1": 1050, "x2": 1520, "y2": 1070},
            "enabled": True, "confidence": 0.9, "scope": "taskbar",
        },
        # OCR text on desktop background (should be rejected)
        {
            "id": "cand_3", "source": "ocr", "role": "text", "text": "回收站",
            "center": {"x": 50, "y": 50},
            "bbox": {"x1": 40, "y1": 40, "x2": 60, "y2": 60},
            "enabled": True, "confidence": 0.9, "scope": "desktop",
        },
    ]
    fg_info = {"available": True, "process_name": "WeChat.exe", "rect": fg_rect, "taskbar_rect": tb_rect}
    planning = candidates_for_planning("打开微信并给张三发测试", candidates, [], fg_info)
    planning_ids = {c["id"] for c in planning}
    check("张三 (foreground OCR) kept", "cand_1" in planning_ids)
    check("PowerShell (taskbar OCR) rejected", "cand_2" not in planning_ids)
    check("回收站 (desktop OCR) rejected", "cand_3" not in planning_ids)

    print("\n" + "=" * 50)
    print(f"PASS: {len(PASSED)}    FAIL: {len(FAILED)}")
    if FAILED:
        for name, detail in FAILED:
            print(f"  - {name}: {detail}")
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
