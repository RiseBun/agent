"""Deterministic Windows app launch strategy.

Opening an app is an OS-level operation, so the agent should not spend VLM
calls guessing among noisy screen candidates before trying the stable Windows
search path. This module keeps that policy narrow:

- only when TaskIntent.requested_app exists
- never for explicit user actions
- skip/clear as soon as the requested app is foreground
- one launch attempt per requested app, then hand control back to normal agent flow
"""
from __future__ import annotations

import json
import os
from typing import Any

from agent_policy import requested_app_is_foreground


# These are search-query aliases, not app launch rules. Unknown apps fall back
# to the user-facing app name, which keeps the strategy generic.
DEFAULT_QUERY_ALIASES = {
    "记事本": "notepad",
    "notepad": "notepad",
    "计算器": "calc",
    "calculator": "calc",
    "chrome": "chrome",
    "edge": "edge",
    "微信": "微信",
    "wechat": "wechat",
    "weixin": "微信",
    "飞书": "飞书",
    "feishu": "feishu",
    "lark": "lark",
    "powershell": "powershell",
    "vscode": "code",
}


def launch_query(app_name: str) -> str:
    aliases = dict(DEFAULT_QUERY_ALIASES)
    aliases.update(_env_query_aliases())
    key = app_name.strip()
    return aliases.get(key) or aliases.get(key.lower()) or key


def build_app_launch_queue(app_name: str) -> list[dict[str, Any]]:
    query = launch_query(app_name)
    return [
        {"type": "key", "key": "win", "reason": f"[deterministic app launch] open Windows search for {app_name}"},
        {"type": "type", "text": query, "reason": f"[deterministic app launch] search for {app_name}"},
        {"type": "key", "key": "enter", "reason": f"[deterministic app launch] launch {app_name} from search"},
        {"type": "wait", "seconds": 1.5, "reason": f"[deterministic app launch] wait for {app_name} to reach foreground"},
    ]


def next_app_launch_action(
    task: str,
    intent,
    candidates: list[dict[str, Any]],
    history: list[str],
    foreground_info: dict[str, Any] | None,
    queue: list[dict[str, Any]],
    attempted_apps: set[str],
) -> dict[str, Any] | None:
    app_name = intent.requested_app
    if not app_name or intent.explicit_action:
        queue.clear()
        return None
    if requested_app_is_foreground(task, candidates, history, foreground_info):
        queue.clear()
        return None
    if not queue:
        if app_name in attempted_apps:
            return None
        attempted_apps.add(app_name)
        queue.extend(build_app_launch_queue(app_name))
    return queue.pop(0)


def _env_query_aliases() -> dict[str, str]:
    raw = os.getenv("APP_LAUNCH_QUERY_ALIASES", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {
        str(key): str(value)
        for key, value in parsed.items()
        if str(key).strip() and str(value).strip()
    }
