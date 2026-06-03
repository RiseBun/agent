"""Tests for pc_agent.intent: TaskIntent inference and explicit-action detection.

Run: .\\.conda-env\\python.exe tests\\test_task_intent.py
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
    from pc_agent.intent import (
        KEY_ALIASES,
        MODIFIERS,
        TaskIntent,
        _normalize_key,
        app_is_browser,
        format_task_intent_block,
        has_web_intent,
        infer_explicit_action,
        infer_message_intent,
        infer_requested_app_name,
        infer_task_intent,
    )
    assert KEY_ALIASES  # silence unused-import lint

    section("_normalize_key")
    check("'enter' canonical", _normalize_key("enter") == "enter")
    check("'Enter' case-insensitive", _normalize_key("Enter") == "enter")
    check("'return' alias → enter", _normalize_key("return") == "enter")
    check("'Esc' alias → esc", _normalize_key("Esc") == "esc")
    check("'Tab' canonical", _normalize_key("Tab") == "tab")
    check("'回车' Chinese alias → enter", _normalize_key("回车") == "enter")
    check("'空格键' Chinese alias → space", _normalize_key("空格键") == "space")
    check("'F5' alias → f5", _normalize_key("F5") == "f5")
    check("'F12' alias → f12", _normalize_key("F12") == "f12")
    check("'F13' rejected", _normalize_key("F13") is None)
    check("single 'a' → 'a'", _normalize_key("a") == "a")
    check("single 'Z' → 'z'", _normalize_key("Z") == "z")
    check("single '5' → '5'", _normalize_key("5") == "5")
    check("multi-char unknown → None", _normalize_key("xyz") is None)
    check("None input → None", _normalize_key(None) is None)
    check("empty input → None", _normalize_key("") is None)

    section("infer_explicit_action — hotkey")
    check(
        "Ctrl+C",
        infer_explicit_action("Ctrl+C 复制") == {"type": "hotkey", "keys": ["ctrl", "c"]},
        str(infer_explicit_action("Ctrl+C 复制")),
    )
    check(
        "Ctrl + Alt + Delete with spaces",
        infer_explicit_action("按 Ctrl + Alt + Delete 重启")
        == {"type": "hotkey", "keys": ["ctrl", "alt", "delete"]},
        str(infer_explicit_action("按 Ctrl + Alt + Delete 重启")),
    )
    check(
        "WIN+R uppercase",
        infer_explicit_action("WIN+R 打开运行")
        == {"type": "hotkey", "keys": ["win", "r"]},
    )
    check(
        "Ctrl+5 with digit final",
        infer_explicit_action("按 Ctrl+5") == {"type": "hotkey", "keys": ["ctrl", "5"]},
    )
    check(
        "hotkey beats single key for Ctrl+C",
        (infer_explicit_action("Ctrl+C") or {}).get("type") == "hotkey",
    )

    section("infer_explicit_action — single key (Chinese strict, with 键)")
    check(
        "按一下 Win 键 → key win",
        infer_explicit_action("按一下 Win 键打开开始菜单") == {"type": "key", "key": "win"},
    )
    check(
        "按 Enter 键 → key enter",
        infer_explicit_action("按 Enter 键确认") == {"type": "key", "key": "enter"},
    )
    check(
        "按 回车键 → key enter",
        infer_explicit_action("按 回车键 确认") == {"type": "key", "key": "enter"},
    )
    check(
        "按下 Esc 键 → key esc",
        infer_explicit_action("按下 Esc 键退出") == {"type": "key", "key": "esc"},
    )

    section("infer_explicit_action — single key (Chinese loose, no 键)")
    check(
        "按下 Tab → key tab",
        infer_explicit_action("按下 Tab") == {"type": "key", "key": "tab"},
    )
    check(
        "按 F5 → key f5",
        infer_explicit_action("按 F5 刷新") == {"type": "key", "key": "f5"},
    )
    check(
        "按 Ctrl loose rejected (modifier)",
        infer_explicit_action("按 Ctrl 复制粘贴") is None,
        str(infer_explicit_action("按 Ctrl 复制粘贴")),
    )

    section("infer_explicit_action — single key (English)")
    check(
        "press F5 → key f5",
        infer_explicit_action("press F5 to refresh") == {"type": "key", "key": "f5"},
    )
    check(
        "press the Esc key",
        infer_explicit_action("press the Esc key") == {"type": "key", "key": "esc"},
    )
    check(
        "tap Enter",
        infer_explicit_action("tap Enter") == {"type": "key", "key": "enter"},
    )
    check(
        "press play rejected",
        infer_explicit_action("press play to start") is None,
    )

    section("infer_explicit_action — type quoted")
    check(
        '输入 "hello world"',
        infer_explicit_action('输入 "hello world"') == {"type": "type", "text": "hello world"},
    )
    check(
        "type 'abc'",
        infer_explicit_action("type 'abc'") == {"type": "type", "text": "abc"},
    )
    check(
        '输入"已完成" no space',
        infer_explicit_action('请输入"已完成"') == {"type": "type", "text": "已完成"},
    )
    check(
        "输入「hello」 corner brackets",
        infer_explicit_action("输入「hello」") == {"type": "type", "text": "hello"},
    )

    section("infer_explicit_action — negatives")
    for task, label in [
        ("按时打开微信", "按时 ≠ key press"),
        ("复制粘贴这段文字", "no explicit key"),
        ("你好", "irrelevant"),
        ("", "empty"),
        ("输入用户名", "no quotes"),
        ("打开微信", "no action"),
    ]:
        result = infer_explicit_action(task)
        check(f"{label}: {task!r} → None", result is None, str(result))

    section("infer_requested_app_name")
    check("打开微信", infer_requested_app_name("打开微信") == "微信")
    check("open Chrome", infer_requested_app_name("open Chrome to search") == "Chrome")
    check("启动 VSCode", infer_requested_app_name("启动 VSCode") == "VSCode")
    check("不相关 → None", infer_requested_app_name("你好世界") is None)

    section("infer_message_intent")
    check(
        "给张三发测试",
        infer_message_intent("打开微信给张三发测试") == ("张三", "测试"),
    )
    check("无 message intent → None", infer_message_intent("找到回收站") is None)

    section("has_web_intent")
    check("google → True", has_web_intent("打开 google.com 搜索") is True)
    check("下载 → True", has_web_intent("下载安装包") is True)
    check("浏览器 → True", has_web_intent("打开浏览器") is True)
    check("纯应用 → False", has_web_intent("打开微信") is False)

    section("app_is_browser")
    check("Chrome → True", app_is_browser("Chrome") is True)
    check("edge → True", app_is_browser("edge") is True)
    check("微信 → False", app_is_browser("微信") is False)
    check("None → False", app_is_browser(None) is False)

    section("infer_task_intent (aggregate)")
    intent = infer_task_intent("打开微信给张三发测试")
    check("aggregate.requested_app=微信", intent.requested_app == "微信")
    check("aggregate.message=(张三, 测试)", intent.message == ("张三", "测试"))
    check("aggregate.has_web_intent=False", intent.has_web_intent is False)
    check("aggregate.explicit_action=None", intent.explicit_action is None)

    intent2 = infer_task_intent("按一下 Win 键打开开始菜单")
    check(
        "explicit_action win",
        intent2.explicit_action == {"type": "key", "key": "win"},
    )

    intent3 = infer_task_intent("打开浏览器搜索 python 教程")
    check("has_web_intent True with browser", intent3.has_web_intent is True)
    check("requested_app=浏览器", intent3.requested_app == "浏览器")

    section("format_task_intent_block — non-null fields")
    intent_full = TaskIntent(
        requested_app="微信",
        explicit_action={"type": "key", "key": "win"},
        message=("张三", "测试"),
        has_web_intent=True,
    )
    block = format_task_intent_block(intent_full)
    check("includes TASK_INTENT header", block.startswith("TASK_INTENT:"))
    check("includes requested_app", "requested_app: 微信" in block)
    check("includes explicit_action JSON", '"key": "win"' in block)
    check(
        "includes message struct",
        '"张三"' in block and '"测试"' in block,
    )
    check("has_web_intent: true", "has_web_intent: true" in block)

    section("format_task_intent_block — all null shows null")
    intent_empty = TaskIntent(
        requested_app=None,
        explicit_action=None,
        message=None,
        has_web_intent=False,
    )
    block_empty = format_task_intent_block(intent_empty)
    check("requested_app: null", "requested_app: null" in block_empty)
    check("explicit_action: null", "explicit_action: null" in block_empty)
    check("message: null", "message: null" in block_empty)
    check("has_web_intent: false", "has_web_intent: false" in block_empty)

    section("MODIFIERS contents")
    check("ctrl in MODIFIERS", "ctrl" in MODIFIERS)
    check("win in MODIFIERS", "win" in MODIFIERS)
    check("enter NOT in MODIFIERS", "enter" not in MODIFIERS)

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
