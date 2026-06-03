"""Per-run event tracer + embedded HTTP viewer for agent observability.

Emits structured events for every decision the agent makes - perception,
candidate fusion, VLM I/O, action validation, execution, feedback. Events
persist to .runs/<run_id>/events.jsonl plus screenshots; an embedded FastAPI
server (default 127.0.0.1:8770) streams live events over SSE and serves a
single-page viewer.

Env: TRACE_ENABLED (1) / TRACE_HOST (127.0.0.1) / TRACE_PORT (8770) / TRACE_DIR (.runs)
"""
from __future__ import annotations

import atexit
import base64
import json
import os
import socket
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

TRACE_ENABLED = os.getenv("TRACE_ENABLED", "1") != "0"
TRACE_HOST = os.getenv("TRACE_HOST", "127.0.0.1")
TRACE_PORT = int(os.getenv("TRACE_PORT", "8770"))
TRACE_DIR = Path(os.getenv("TRACE_DIR", ".runs")).resolve()

_HERE = Path(__file__).resolve().parent
VIEWER_HTML = _HERE / "assets" / "trace_viewer.html"


class Tracer:
    def __init__(self, run_id: str, run_dir: Path, task: str) -> None:
        self.run_id = run_id
        self.run_dir = run_dir
        self.screenshot_dir = run_dir / "screenshots"
        self.events_path = run_dir / "events.jsonl"
        self.meta_path = run_dir / "meta.json"
        self.task = task
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._completed = False
        self._current_step: int | None = None
        self._started_at = time.time()


    def set_step(self, step: int) -> None:
        with self._lock:
            self._current_step = step

    def event(self, event_type: str, data: dict[str, Any] | None = None) -> None:
        with self._cond:
            record = {
                "seq": len(self._events),
                "ts": time.time(),
                "step": self._current_step,
                "type": event_type,
                "data": data or {},
            }
            self._events.append(record)
            try:
                with self.events_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception:
                pass
            self._cond.notify_all()

    def save_screenshot(self, image_b64: str, label: str = "screenshot") -> str | None:
        try:
            self.screenshot_dir.mkdir(parents=True, exist_ok=True)
            step_part = f"{self._current_step:03d}" if self._current_step is not None else "init"
            filename = f"{step_part}_{label}_{int(time.time() * 1000)}.jpg"
            path = self.screenshot_dir / filename
            path.write_bytes(base64.b64decode(image_b64))
            return f"screenshots/{filename}"
        except Exception:
            return None

    def end(self, status: str, reason: str = "") -> None:
        with self._cond:
            if self._completed:
                return
            ended_at = time.time()
            # Append task_end inside the same critical section so SSE consumers
            # never see _completed=True without task_end already in the buffer.
            record = {
                "seq": len(self._events),
                "ts": ended_at,
                "step": self._current_step,
                "type": "task_end",
                "data": {"status": status, "reason": reason},
            }
            self._events.append(record)
            try:
                with self.events_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception:
                pass
            payload = {
                "run_id": self.run_id,
                "task": self.task,
                "status": status,
                "reason": reason,
                "started_at": self._started_at,
                "ended_at": ended_at,
                "duration": ended_at - self._started_at,
                "steps": self._current_step or 0,
            }
            try:
                self.meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass
            self._completed = True
            self._cond.notify_all()

    def events_since(self, cursor: int) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events[cursor:])

    def wait_for_events(self, cursor: int, timeout: float) -> None:
        with self._cond:
            if len(self._events) > cursor or self._completed:
                return
            self._cond.wait(timeout=timeout)

    @property
    def completed(self) -> bool:
        with self._lock:
            return self._completed


class _NoopTracer:
    """Drop-in replacement when TRACE_ENABLED=0. Methods are no-ops."""
    run_id = ""
    completed = True

    def set_step(self, step: int) -> None: pass
    def event(self, event_type: str, data: dict[str, Any] | None = None) -> None: pass
    def save_screenshot(self, image_b64: str, label: str = "screenshot") -> str | None: return None
    def end(self, status: str, reason: str = "") -> None: pass
    def events_since(self, cursor: int) -> list[dict[str, Any]]: return []
    def wait_for_events(self, cursor: int, timeout: float) -> None: time.sleep(timeout)


_NOOP = _NoopTracer()
_runs_lock = threading.Lock()
_runs: dict[str, Tracer] = {}
_current: Tracer | _NoopTracer = _NOOP
_server_started = False
_server_lock = threading.Lock()


def current() -> Tracer | _NoopTracer:
    return _current


def start_run(task: str) -> Tracer | _NoopTracer:
    """Begin a new traced run. Returns _NOOP if tracing disabled or setup fails."""
    global _current
    if not TRACE_ENABLED:
        _current = _NOOP
        return _NOOP
    try:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        run_dir = TRACE_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        tracer = Tracer(run_id, run_dir, task)
    except Exception as exc:
        print(f"[trace] failed to start run: {exc}; tracing disabled this session")
        _current = _NOOP
        return _NOOP
    with _runs_lock:
        _runs[run_id] = tracer
    _current = tracer
    tracer.event("task_start", {"task": task, "run_id": run_id})
    _ensure_server_started()
    return tracer


def _atexit_close_running() -> None:
    with _runs_lock:
        running = [t for t in _runs.values() if not t.completed]
    for tracer in running:
        try:
            tracer.end("crashed", "process exit without explicit end")
        except Exception:
            pass


atexit.register(_atexit_close_running)


def _ensure_server_started() -> None:
    global _server_started
    with _server_lock:
        if _server_started:
            return
        if not _port_available(TRACE_HOST, TRACE_PORT):
            print(f"[trace] viewer port {TRACE_PORT} already in use; assume viewer already running at http://{TRACE_HOST}:{TRACE_PORT}/")
            _server_started = True
            return
        try:
            thread = threading.Thread(target=_run_server, name="agent-trace-server", daemon=True)
            thread.start()
            _server_started = True
            print(f"[trace] viewer at http://{TRACE_HOST}:{TRACE_PORT}/  (run_id={_current.run_id})")
        except Exception as exc:
            print(f"[trace] failed to start viewer server: {exc}")


def _port_available(host: str, port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _run_server() -> None:
    try:
        import uvicorn
    except ImportError:
        print("[trace] uvicorn not installed; viewer disabled. Events still persist to .runs/")
        return
    app = _build_app()
    config = uvicorn.Config(app, host=TRACE_HOST, port=TRACE_PORT, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    try:
        server.run()
    except Exception as exc:
        print(f"[trace] viewer server stopped: {exc}")


def _build_app():
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse, JSONResponse

    app = FastAPI(title="Agent Trace Viewer")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not VIEWER_HTML.exists():
            return HTMLResponse("<h1>trace_viewer.html missing</h1>", status_code=500)
        return HTMLResponse(VIEWER_HTML.read_text(encoding="utf-8"))

    @app.get("/api/runs")
    def list_runs() -> dict[str, Any]:
        return {"runs": _list_runs_from_disk()}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        record = _load_run(run_id)
        if record is None:
            raise HTTPException(404, f"run not found: {run_id}")
        return record

    @app.get("/api/runs/{run_id}/screenshots/{filename}")
    def get_screenshot(run_id: str, filename: str) -> FileResponse:
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(400, "invalid filename")
        path = TRACE_DIR / run_id / "screenshots" / filename
        if not path.is_file():
            raise HTTPException(404, "screenshot not found")
        return FileResponse(str(path), media_type="image/jpeg")

    @app.get("/api/runs/{run_id}/stream")
    def stream(run_id: str):
        return StreamingResponse(_sse_for_run(run_id), media_type="text/event-stream")

    @app.get("/api/active")
    def active() -> JSONResponse:
        with _runs_lock:
            running = [rid for rid, t in _runs.items() if not t.completed]
        return JSONResponse({"active": running, "current": _current.run_id if _current is not _NOOP else None})

    return app


def _sse_for_run(run_id: str):
    with _runs_lock:
        tracer = _runs.get(run_id)
    if tracer is not None:
        cursor = 0
        while True:
            for ev in tracer.events_since(cursor):
                cursor = ev["seq"] + 1
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            if tracer.completed:
                yield "event: end\ndata: {}\n\n"
                return
            tracer.wait_for_events(cursor, timeout=10.0)
            yield ": keepalive\n\n"
        return
    record = _load_run(run_id)
    if record is None:
        yield "event: error\ndata: {\"error\":\"run not found\"}\n\n"
        return
    for ev in record["events"]:
        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
    yield "event: end\ndata: {}\n\n"


def _list_runs_from_disk() -> list[dict[str, Any]]:
    if not TRACE_DIR.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for child in sorted(TRACE_DIR.iterdir(), reverse=True):
        if not child.is_dir():
            continue
        meta_path = child / "meta.json"
        with _runs_lock:
            tracer = _runs.get(child.name)
        if tracer is not None and not tracer.completed:
            rows.append({"run_id": child.name, "task": tracer.task, "status": "running",
                         "started_at": tracer._started_at, "duration": time.time() - tracer._started_at,
                         "steps": tracer._current_step or 0})
            continue
        if meta_path.is_file():
            try:
                rows.append(json.loads(meta_path.read_text(encoding="utf-8")))
                continue
            except Exception:
                pass
        rows.append({"run_id": child.name, "task": "(unknown)", "status": "unknown",
                     "started_at": 0, "duration": 0, "steps": 0})
    return rows


def _load_run(run_id: str) -> dict[str, Any] | None:
    run_dir = TRACE_DIR / run_id
    if not run_dir.is_dir():
        return None
    events: list[dict[str, Any]] = []
    events_path = run_dir / "events.jsonl"
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except Exception:
                continue
    meta: dict[str, Any] = {}
    meta_path = run_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    with _runs_lock:
        tracer = _runs.get(run_id)
    if tracer is not None:
        meta = {"run_id": run_id, "task": tracer.task,
                "status": "completed" if tracer.completed else "running",
                "started_at": tracer._started_at,
                "duration": time.time() - tracer._started_at,
                "steps": tracer._current_step or 0,
                **meta}
    return {"meta": meta, "events": events}


def serve_only() -> None:
    """Standalone viewer mode: only serve past runs from disk, no agent loop."""
    global _server_started
    if not _port_available(TRACE_HOST, TRACE_PORT):
        print(f"[trace] port {TRACE_PORT} already in use")
        return
    print(f"[trace] viewer at http://{TRACE_HOST}:{TRACE_PORT}/  (read-only mode, runs dir: {TRACE_DIR})")
    _server_started = True
    _run_server()


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        serve_only()
    else:
        print("Usage: python -m pc_agent.trace serve")
