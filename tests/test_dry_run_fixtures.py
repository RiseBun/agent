r"""Dry-run policy fixtures for planning-time candidate filtering.

These tests do not call the VLM and do not execute local actions. They model
the planner: given candidates and a task, which become visible to the LLM and
which are rejected with a follow-up reason.

Run: .\.conda-env\python.exe tests\test_dry_run_fixtures.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pc_agent.policy import (
    PlanningView,
    build_planning_view,
    pointer_outside_planning_reason,
)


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


def candidate(
    cid: str,
    source: str,
    role: str,
    text: str,
    scope: str,
    bbox: tuple[int, int, int, int],
    *,
    raw_role: str = "",
) -> dict[str, Any]:
    x1, y1, x2, y2 = bbox
    return {
        "id": cid,
        "source": source,
        "role": role,
        "text": text,
        "scope": scope,
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "center": {"x": (x1 + x2) // 2, "y": (y1 + y2) // 2},
        "enabled": True,
        "confidence": 1.0,
        "raw_role": raw_role,
        "raw": {"source": scope, "name": text, "role": raw_role},
    }


def main() -> int:
    task = "打开微信并给张三发测试"
    foreground_info = {"available": True, "process_name": "WeChat.exe"}
    candidates = [
        candidate("cand_1", "uia", "window", "微信", "foreground", (100, 100, 900, 700), raw_role="WindowControl"),
        candidate("cand_2", "ocr", "text", "张三", "foreground", (220, 260, 260, 285)),
        candidate("cand_3", "uia", "button", "Chrome", "taskbar", (1200, 1040, 1280, 1080), raw_role="ButtonControl"),
        candidate("cand_4", "ocr", "text", "PowerShell", "taskbar", (1400, 1045, 1500, 1075)),
        candidate("cand_5", "uia", "input", "Address and search bar", "foreground", (180, 140, 700, 170), raw_role="EditControl"),
    ]

    section("planner candidate filtering")
    view = build_planning_view(task, candidates, [], foreground_info)
    visible_ids = {item["id"] for item in view.visible}
    check("foreground OCR contact remains visible", "cand_2" in visible_ids)
    check("foreground root window hidden", "cand_1" not in visible_ids)
    check("taskbar Chrome button hidden", "cand_3" not in visible_ids)
    check("taskbar OCR hidden when requested app is foreground", "cand_4" not in visible_ids)
    check("browser address bar hidden for non-browser app task", "cand_5" not in visible_ids)

    section("rejection reasons embed actionable guidance")
    check(
        "cand_1 rejection mentions root window or in-app target",
        any(token in view.rejected.get("cand_1", "") for token in ("root app window", "foreground root window", "in-app target")),
        view.rejected.get("cand_1", ""),
    )
    check(
        "cand_3 rejection mentions outside foreground app",
        "outside the requested foreground app" in view.rejected.get("cand_3", ""),
        view.rejected.get("cand_3", ""),
    )
    check(
        "cand_4 rejection mentions outside foreground app",
        "outside the requested foreground app" in view.rejected.get("cand_4", ""),
        view.rejected.get("cand_4", ""),
    )
    check(
        "cand_5 rejection mentions browser detour",
        "browser detour" in view.rejected.get("cand_5", ""),
        view.rejected.get("cand_5", ""),
    )

    section("model chose hidden candidate")
    hidden_action = {"type": "click", "candidate_id": "cand_4"}
    hidden_reason = pointer_outside_planning_reason(hidden_action, view, candidates)
    check(
        "hidden taskbar candidate rejected before execution with planner reason",
        hidden_reason is not None and "outside the requested foreground app" in hidden_reason,
        str(hidden_reason),
    )

    section("model chose foreground window")
    window_action = {"type": "click", "candidate_id": "cand_1"}
    window_reason = pointer_outside_planning_reason(window_action, view, candidates)
    check(
        "foreground root window click rejected with in-app guidance",
        window_reason is not None
        and any(token in window_reason for token in ("root app window", "foreground root window", "in-app target")),
        str(window_reason),
    )

    section("model chose browser detour")
    browser_action = {"type": "click", "candidate_id": "cand_5"}
    detour_reason = pointer_outside_planning_reason(browser_action, view, candidates)
    check(
        "browser/address-bar detour rejected via planner reason",
        detour_reason is not None and "browser detour" in detour_reason,
        str(detour_reason),
    )

    section("model chose hallucinated id")
    bogus_action = {"type": "click", "candidate_id": "cand_999"}
    bogus_reason = pointer_outside_planning_reason(bogus_action, view, candidates)
    check(
        "hallucinated id rejected with not-in-CANDIDATES message",
        bogus_reason is not None and "not in CANDIDATES" in bogus_reason,
        str(bogus_reason),
    )

    section("visible candidate passes the gate")
    visible_action = {"type": "click", "candidate_id": "cand_2"}
    pass_reason = pointer_outside_planning_reason(visible_action, view, candidates)
    check("visible candidate is not rejected", pass_reason is None, str(pass_reason))

    section("PlanningView is the type re-exported from cloud")
    check("PlanningView is a class", isinstance(view, PlanningView))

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
