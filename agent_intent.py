"""Task intent extraction: parse the user's task into a structured TaskIntent.

Single source of truth for "what does the user want?" Used by agent_vlm to
build the TASK_INTENT block in the VLM prompt and by agent_policy for the
candidate-filtering predicates that depend on task semantics.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


MODIFIERS = {"ctrl", "shift", "alt", "win", "cmd", "meta"}

KEY_ALIASES: dict[str, str] = {
    # English canonical / common aliases (lowercased on lookup)
    "enter": "enter", "return": "enter",
    "esc": "esc", "escape": "esc",
    "tab": "tab",
    "space": "space", "spacebar": "space",
    "backspace": "backspace", "bs": "backspace",
    "delete": "delete", "del": "delete",
    "insert": "insert", "ins": "insert",
    "home": "home", "end": "end",
    "pageup": "pageup", "pgup": "pageup",
    "pagedown": "pagedown", "pgdn": "pagedown",
    "up": "up", "down": "down", "left": "left", "right": "right",
    "uparrow": "up", "downarrow": "down", "leftarrow": "left", "rightarrow": "right",
    # Modifiers
    "ctrl": "ctrl", "control": "ctrl",
    "shift": "shift",
    "alt": "alt",
    "win": "win", "windows": "win", "winkey": "win", "winleft": "win", "winright": "win",
    "cmd": "cmd", "command": "cmd",
    "meta": "meta",
    # Chinese aliases
    "回车": "enter", "回车键": "enter",
    "空格": "space", "空格键": "space",
    "退格": "backspace", "退格键": "backspace",
    "删除": "delete", "删除键": "delete",
    "退出": "esc", "退出键": "esc",
    "上箭头": "up", "下箭头": "down", "左箭头": "left", "右箭头": "right",
    "windows键": "win",
}
for _i in range(1, 13):
    KEY_ALIASES[f"f{_i}"] = f"f{_i}"


def _normalize_key(token: str | None) -> str | None:
    if not token:
        return None
    s = token.strip().lower()
    if s in KEY_ALIASES:
        return KEY_ALIASES[s]
    if len(s) == 1 and s.isalnum() and s.isascii():
        return s
    return None


@dataclass(frozen=True)
class SuccessCriterion:
    """A deterministic check that proves the task was completed.

    Used to veto premature `done` actions from the VLM. If the model says
    done but criteria fail, we reject the done and let the model continue.
    """
    kind: str  # "foreground_process" | "text_sent" | "recipient_visible"
    expected: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class TaskIntent:
    requested_app: str | None
    explicit_action: dict[str, Any] | None
    message: tuple[str, str] | None
    has_web_intent: bool
    plan: list[str] | None = None
    success_criteria: list[SuccessCriterion] | None = None


# Plan generation: pattern-based, cheap. VLM can re-plan, but a static plan
# gives the model a checklist to mark progress against.
def _build_plan(task: str, requested_app: str | None, message: tuple[str, str] | None) -> list[str] | None:
    """Generate a 3-5 step checklist for the task. VLM self-reports progress.

    Heuristics only. If the task is single-action (explicit hotkey / type), no
    plan is needed. Returns None when we can't infer enough.
    """
    plan: list[str] = []
    explicit = infer_explicit_action(task)
    if explicit:
        return None

    has_app = bool(requested_app)
    has_msg = message is not None

    if has_app and not has_msg:
        plan = [
            f"Open {requested_app}",
            "Verify the app is in the foreground",
            "Complete the task described by the user",
        ]
    elif has_app and has_msg:
        recipient, _ = message
        plan = [
            f"Open {requested_app}",
            f"Open chat with {recipient} (use Ctrl+F if no in-app candidate matches)",
            "Type the message in the input field",
            "Send the message (Enter or click Send)",
        ]
    elif has_msg and not has_app:
        recipient, _ = message
        plan = [
            f"Open the messaging app (or use whichever is foreground)",
            f"Open chat with {recipient}",
            "Type the message",
            "Send the message",
        ]
    else:
        # Generic multi-step heuristic
        if any(k in task for k in ("打开", "启动", "open", "launch", "run")):
            plan = [
                "Open the requested app",
                "Complete the task in the app",
            ]
        else:
            return None

    return plan[:5]


# Process name mapping for foreground_process success criterion. Kept in sync
# with agent_policy.REQUESTED_APP_PROCESSES — duplicated here to avoid circular
# import (agent_policy imports from agent_intent).
_APP_PROCESS_NAMES: dict[str, tuple[str, ...]] = {
    "微信": ("wechat.exe", "weixin.exe"),
    "weixin": ("wechat.exe", "weixin.exe"),
    "wechat": ("wechat.exe", "weixin.exe"),
    "飞书": ("feishu.exe", "lark.exe"),
    "feishu": ("feishu.exe", "lark.exe"),
    "lark": ("feishu.exe", "lark.exe"),
    "qq": ("qq.exe", "tim.exe"),
    "钉钉": ("dingtalk.exe",),
    "dingtalk": ("dingtalk.exe",),
    "记事本": ("notepad.exe",),
    "notepad": ("notepad.exe",),
    "chrome": ("chrome.exe",),
    "edge": ("msedge.exe",),
    "powershell": ("powershell.exe", "pwsh.exe"),
    "vscode": ("code.exe",),
    "浏览器": ("chrome.exe", "msedge.exe", "firefox.exe"),
}


def _app_to_processes(app_name: str) -> tuple[str, ...]:
    return _APP_PROCESS_NAMES.get(app_name) or _APP_PROCESS_NAMES.get(app_name.lower(), ())


def _build_success_criteria(
    task: str,
    requested_app: str | None,
    message: tuple[str, str] | None,
) -> list[SuccessCriterion] | None:
    """Build deterministic success criteria from task structure.

    Used to veto premature `done` from the VLM. Single-action tasks (hotkey,
    quoted type) skip criteria — model self-judges. For app-only tasks: just
    foreground process. For message tasks: foreground + recipient visible +
    text sent (text appears OUTSIDE the input field).
    """
    if infer_explicit_action(task):
        return None

    criteria: list[SuccessCriterion] = []

    if requested_app:
        procs = _app_to_processes(requested_app)
        if procs:
            criteria.append(SuccessCriterion(
                kind="foreground_process",
                expected=procs,
                description=f"foreground process is {requested_app} ({'/'.join(procs)})",
            ))

    if message:
        recipient, msg_text = message
        if recipient:
            criteria.append(SuccessCriterion(
                kind="recipient_visible",
                expected=(recipient,),
                description=f"recipient {recipient!r} chat is open / visible",
            ))
        if msg_text:
            criteria.append(SuccessCriterion(
                kind="text_sent",
                expected=(msg_text,),
                description=f"message text {msg_text!r} appears in chat (sent, not just typed in input)",
            ))

    return criteria or None


# Hotkey: at least one modifier joined by '+' to one or more tokens.
# Matched first so "Ctrl+C" never gets parsed as a bare 'c'.
_HOTKEY_RE = re.compile(
    r"(?P<combo>(?:ctrl|shift|alt|win|cmd|meta)(?:\s*\+\s*[A-Za-z0-9]+)+)",
    re.IGNORECASE,
)

# Strict Chinese: must end in 键. Allows any captured token; key is validated
# via KEY_ALIASES. Includes modifier keys when the user explicitly says "Ctrl 键".
_CN_KEY_RE_STRICT = re.compile(
    r"(?:按一下|按下|敲|按)\s*(?P<key>[A-Za-z0-9一-鿿]+?)\s*键"
)

# Loose Chinese: no 键 suffix; only ASCII tokens accepted to avoid greedy
# Chinese capture. Modifiers are rejected at validation time to avoid false
# positives like "按 Ctrl 复制粘贴".
_CN_KEY_RE_LOOSE = re.compile(
    r"(?:按一下|按下|敲|按)\s+(?P<key>[A-Za-z]+\d*|F\d{1,2})",
    re.IGNORECASE,
)

# English: press / hit / tap + (the)? + key + (key)?
_EN_KEY_RE = re.compile(
    r"(?:press|hit|tap)\s+(?:the\s+)?(?P<key>[A-Za-z]+\d*|F\d{1,2})(?:\s+key)?",
    re.IGNORECASE,
)

# Quoted typing. "enter" intentionally excluded — too ambiguous in English.
_TYPE_PATTERNS = (
    re.compile(r'(?:输入|键入|敲入|type)\s*"([^"]+)"', re.IGNORECASE),
    re.compile(r"(?:输入|键入|敲入|type)\s*'([^']+)'", re.IGNORECASE),
    re.compile(r"(?:输入|键入|敲入)\s*[「『]([^」』]+)[」』]"),
)


def _match_hotkey(task: str) -> dict[str, Any] | None:
    match = _HOTKEY_RE.search(task)
    if not match:
        return None
    parts = [p.strip() for p in match.group("combo").split("+")]
    if len(parts) < 2:
        return None
    normalized = [_normalize_key(p) for p in parts]
    if any(n is None for n in normalized):
        return None
    if normalized[0] not in MODIFIERS:
        return None
    # All but last must be modifiers (chain of mods + final key).
    for piece in normalized[:-1]:
        if piece not in MODIFIERS:
            return None
    return {"type": "hotkey", "keys": normalized}


def _match_single_key(task: str) -> dict[str, Any] | None:
    # Strict CN: 键 suffix mandates the user named a key explicitly; modifiers ok.
    m = _CN_KEY_RE_STRICT.search(task)
    if m:
        key = _normalize_key(m.group("key"))
        if key:
            return {"type": "key", "key": key}
    # Loose CN: no 键 suffix; reject bare modifiers to avoid 按 Ctrl 复制粘贴 false positive.
    m = _CN_KEY_RE_LOOSE.search(task)
    if m:
        key = _normalize_key(m.group("key"))
        if key and key not in MODIFIERS:
            return {"type": "key", "key": key}
    # English press/hit/tap: trust modifiers too ("press the Ctrl key" is valid).
    m = _EN_KEY_RE.search(task)
    if m:
        key = _normalize_key(m.group("key"))
        if key:
            return {"type": "key", "key": key}
    return None


def _match_type_text(task: str) -> dict[str, Any] | None:
    for pattern in _TYPE_PATTERNS:
        m = pattern.search(task)
        if m:
            text = m.group(1).strip()
            if text:
                return {"type": "type", "text": text}
    return None


def infer_explicit_action(task: str) -> dict[str, Any] | None:
    """Return a high-confidence action the user explicitly named, or None.

    Priority: hotkey > single key > quoted type. Hotkey first so "Ctrl+C" is
    never parsed as bare 'c'.
    """
    return _match_hotkey(task) or _match_single_key(task) or _match_type_text(task)


def infer_requested_app_name(task: str) -> str | None:
    compact = "".join(task.split())
    for app_name in ("微信", "记事本", "浏览器", "Chrome", "Edge", "VSCode", "PowerShell"):
        if app_name.lower() in compact.lower():
            return app_name
    match = re.search(r"(?:打开|启动|运行)(?P<app>[^，。,. ]{1,20})", task)
    if match:
        return match.group("app").strip()
    return None


def infer_message_intent(task: str) -> tuple[str, str] | None:
    compact = " ".join(task.split())
    # "给我X发Y": 我 is dative, X is recipient. Tried first so the bare pattern
    # below doesn't absorb 我 into the recipient ("给我文件传输助手发..." → 文件传输助手).
    match = re.search(r"给我(?P<recipient>.+?)发(?P<message>.+)$", compact)
    if not match:
        match = re.search(r"给(?P<recipient>.+?)发(?P<message>.+)$", compact)
    if not match:
        return None
    recipient = match.group("recipient").strip(" ，。,.")
    message = match.group("message").strip(" ，。,.")
    if not recipient or not message:
        return None
    return recipient[:40], message[:120]


def has_web_intent(task: str) -> bool:
    text = task.lower()
    return any(
        keyword in text
        for keyword in (
            "http://", "https://", "url", "web", "browser", "chrome", "edge",
            "网页", "网站", "网址", "浏览器", "下载", "安装", "百度", "google",
        )
    )


def app_is_browser(app_name: str | None) -> bool:
    if not app_name:
        return False
    text = app_name.lower()
    return any(keyword in text for keyword in ("chrome", "edge", "browser", "浏览器"))


def infer_task_intent(task: str) -> TaskIntent:
    requested_app = infer_requested_app_name(task)
    message = infer_message_intent(task)
    plan = _build_plan(task, requested_app, message)
    success_criteria = _build_success_criteria(task, requested_app, message)
    return TaskIntent(
        requested_app=requested_app,
        explicit_action=infer_explicit_action(task),
        message=message,
        has_web_intent=has_web_intent(task),
        plan=plan,
        success_criteria=success_criteria,
    )


def format_task_intent_block(intent: TaskIntent) -> str:
    """Render TaskIntent as a labeled block for the VLM user prompt.

    Always emits all fields (null when unset) so the model can reference them
    by name in the decision procedure.
    """
    lines = ["TASK_INTENT:"]
    lines.append(f"  requested_app: {intent.requested_app or 'null'}")
    if intent.explicit_action:
        lines.append(
            f"  explicit_action: {json.dumps(intent.explicit_action, ensure_ascii=False)}"
        )
    else:
        lines.append("  explicit_action: null")
    if intent.message:
        recipient, message = intent.message
        lines.append(
            f"  message: {{recipient: {json.dumps(recipient, ensure_ascii=False)}, "
            f"message: {json.dumps(message, ensure_ascii=False)}}}"
        )
    else:
        lines.append("  message: null")
    lines.append(f"  has_web_intent: {str(intent.has_web_intent).lower()}")
    if intent.plan:
        lines.append("  plan:")
        for i, step in enumerate(intent.plan, 1):
            lines.append(f"    {i}. {step}")
        lines.append("  current_step: (model self-reports which step is next in the 'reason' field)")
    else:
        lines.append("  plan: null (single-action task)")
    if intent.success_criteria:
        lines.append("  success_criteria (the agent harness verifies these before accepting your `done`):")
        for i, c in enumerate(intent.success_criteria, 1):
            lines.append(f"    {i}. {c.description}")
    else:
        lines.append("  success_criteria: null (model judges done without external verification)")
    return "\n".join(lines)
