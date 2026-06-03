import base64
import io
import sys
import time
from typing import Any

import mss
import pyautogui
import pyperclip
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image
from pydantic import BaseModel

from .actions import ActionValidationError, validate_action

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(-4)
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
    try:
        _kernel32 = ctypes.windll.kernel32
        _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        _kernel32.OpenProcess.restype = wintypes.HANDLE
        _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        _kernel32.CloseHandle.restype = wintypes.BOOL
        _kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)
        ]
        _kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    except Exception:
        pass


def _win_foreground_info() -> dict[str, Any]:
    if sys.platform != "win32":
        return {"available": False, "reason": "not windows"}
    try:
        user32 = ctypes.windll.user32
        hwnd = int(user32.GetForegroundWindow() or 0)
        info: dict[str, Any] = {"available": True, "hwnd": hwnd}
        if hwnd:
            rect = wintypes.RECT()
            if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                info["rect"] = {"left": rect.left, "top": rect.top, "right": rect.right, "bottom": rect.bottom}
            buf = ctypes.create_unicode_buffer(256)
            if user32.GetClassNameW(hwnd, buf, 256) > 0:
                info["window_class"] = buf.value
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            info["pid"] = int(pid.value)
            info["process_name"] = _win_process_name(int(pid.value))
            info["title"] = _win_window_title(hwnd)
        taskbar_hwnd = int(user32.FindWindowW("Shell_TrayWnd", None) or 0)
        if taskbar_hwnd:
            info["taskbar_hwnd"] = taskbar_hwnd
            rect = wintypes.RECT()
            if user32.GetWindowRect(taskbar_hwnd, ctypes.byref(rect)):
                info["taskbar_rect"] = {"left": rect.left, "top": rect.top, "right": rect.right, "bottom": rect.bottom}
        return info
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def _win_process_name(pid: int) -> str:
    if not pid:
        return ""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    handle = _kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(512)
        size = wintypes.DWORD(512)
        if _kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            full = buf.value
            return full.rsplit("\\", 1)[-1]
    finally:
        _kernel32.CloseHandle(handle)
    return ""


def _win_window_title(hwnd: int) -> str:
    try:
        user32 = ctypes.windll.user32
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return buf.value
    except Exception:
        return ""

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05
POINTER_MOVE_SECONDS = 0.15

app = FastAPI(title="Local Executor")


class Action(BaseModel):
    type: str
    x: int | None = None
    y: int | None = None
    text: str | None = None
    key: str | None = None
    keys: list[str] | None = None
    direction: str | None = None
    amount: int | None = None
    seconds: float | None = None
    from_x: int | None = None
    from_y: int | None = None
    to_x: int | None = None
    to_y: int | None = None


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """
<!doctype html>
<html>
<head><meta charset="utf-8"><title>Local Executor</title></head>
<body>
  <h1>Local Executor</h1>
  <p>Use POST /act to execute mouse and keyboard actions.</p>
  <ul>
    <li><a href="/health">/health</a></li>
    <li><a href="/state">/state</a></li>
    <li><a href="/screenshot">/screenshot</a></li>
    <li><a href="/ui_tree">/ui_tree</a></li>
    <li><a href="/foreground">/foreground</a></li>
    <li><a href="/ocr">/ocr</a></li>
    <li><a href="/omniparser">/omniparser</a></li>
    <li><a href="/candidates">/candidates</a></li>
  </ul>
  <pre>
POST /act
{"type":"move","x":300,"y":300}
{"type":"click","x":300,"y":300}
{"type":"type","text":"hello"}
{"type":"key","key":"enter"}
{"type":"hotkey","keys":["ctrl","l"]}
  </pre>
</body>
</html>
"""


@app.get("/act", response_class=HTMLResponse)
def act_help() -> str:
    return index()


@app.get("/screenshot")
def screenshot() -> dict[str, Any]:
    with mss.mss() as sct:
        mon = sct.monitors[1]
        shot = sct.grab(mon)
        img = Image.frombytes("RGB", shot.size, shot.rgb)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return {
            "image_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "format": "jpeg",
            "width": shot.width,
            "height": shot.height,
        }


@app.get("/state")
def state() -> dict[str, Any]:
    with mss.mss() as sct:
        monitors = [
            {
                "left": mon["left"],
                "top": mon["top"],
                "width": mon["width"],
                "height": mon["height"],
            }
            for mon in sct.monitors
        ]
    pos = pyautogui.position()
    size = pyautogui.size()
    return {
        "status": "ok",
        "mouse": {"x": pos.x, "y": pos.y},
        "screen": {"width": size.width, "height": size.height},
        "monitors": monitors,
    }


@app.get("/ui_tree")
def ui_tree() -> dict[str, Any]:
    try:
        from .ui_tree import enumerate_ui_tree

        return {"elements": enumerate_ui_tree()}
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.get("/foreground")
def foreground() -> dict[str, Any]:
    return _win_foreground_info()


@app.get("/candidates")
def candidates() -> dict[str, Any]:
    try:
        from .candidates import build_candidates
        from .ui_tree import enumerate_ui_tree

        shot = screenshot()
        return build_candidates(
            ui_elements=enumerate_ui_tree(),
            image_b64=shot["image_b64"],
            width=shot["width"],
            height=shot["height"],
            include_diagnostics=True,
        )
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.get("/ocr")
def ocr() -> dict[str, Any]:
    try:
        from .candidates import ocr_candidates

        shot = screenshot()
        return {"candidates": ocr_candidates(shot["image_b64"])}
    except Exception as e:
        raise HTTPException(500, str(e)) from e


@app.get("/omniparser")
def omniparser() -> dict[str, Any]:
    try:
        from .candidates import omniparser_candidates

        shot = screenshot()
        return {"candidates": omniparser_candidates(shot["image_b64"], shot["width"], shot["height"])}
    except Exception as e:
        raise HTTPException(500, str(e)) from e


def _paste_text(text: str) -> None:
    saved = ""
    try:
        saved = pyperclip.paste()
    except Exception:
        pass
    pyperclip.copy(text)
    time.sleep(0.05)
    pyautogui.hotkey("ctrl", "v")
    time.sleep(0.15)
    if saved:
        try:
            pyperclip.copy(saved)
        except Exception:
            pass


@app.post("/act")
def act(action: Action) -> dict[str, str]:
    action_payload = action.model_dump() if hasattr(action, "model_dump") else action.dict()
    try:
        validate_action(action_payload)
    except ActionValidationError as e:
        raise HTTPException(400, str(e)) from e

    t = action.type
    if t == "click":
        pyautogui.moveTo(action.x, action.y, duration=POINTER_MOVE_SECONDS)
        pyautogui.click()
    elif t == "double_click":
        pyautogui.moveTo(action.x, action.y, duration=POINTER_MOVE_SECONDS)
        pyautogui.doubleClick()
    elif t == "right_click":
        pyautogui.moveTo(action.x, action.y, duration=POINTER_MOVE_SECONDS)
        pyautogui.rightClick()
    elif t == "move":
        pyautogui.moveTo(action.x, action.y, duration=POINTER_MOVE_SECONDS)
    elif t == "type":
        if action.text.isascii():
            pyautogui.typewrite(action.text, interval=0.01)
        else:
            _paste_text(action.text)
    elif t == "key":
        pyautogui.press(action.key)
    elif t == "hotkey":
        pyautogui.hotkey(*action.keys)
    elif t == "scroll":
        amount = action.amount if action.amount is not None else 3
        if action.direction == "down":
            amount = -amount
        pyautogui.scroll(amount * 100)
    elif t == "wait":
        time.sleep(action.seconds if action.seconds is not None else 0.5)
    elif t == "drag":
        pyautogui.moveTo(action.from_x, action.from_y, duration=POINTER_MOVE_SECONDS)
        pyautogui.mouseDown()
        try:
            pyautogui.moveTo(action.to_x, action.to_y, duration=0.4)
        finally:
            # Release mouse even if the second moveTo throws — never leave
            # a sticky button down.
            pyautogui.mouseUp()
    elif t == "hold_key":
        seconds = action.seconds if action.seconds is not None else 1.0
        pyautogui.keyDown(action.key)
        try:
            time.sleep(seconds)
        finally:
            pyautogui.keyUp(action.key)
    else:
        raise HTTPException(400, f"unknown action type: {t}")
    return {"status": "ok"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
