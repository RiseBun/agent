r"""Regression tests for core agent wiring.

Run: .\.conda-env\python.exe test_core_regressions.py
"""
from __future__ import annotations

import sys
import traceback
from types import SimpleNamespace


PASSED: list[str] = []
FAILED: list[tuple[str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        PASSED.append(name)
        print(f"  PASS  {name}")
    else:
        FAILED.append((name, detail))
        print(f"  FAIL  {name}  {detail}")


class FakeCompletions:
    def __init__(self, content: str) -> None:
        self.content = content
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class FakeClient:
    def __init__(self, content: str) -> None:
        self.completions = FakeCompletions(content)
        self.chat = SimpleNamespace(completions=self.completions)


class FakeResponse:
    def __init__(self, payload, *, raise_error: Exception | None = None) -> None:
        self.payload = payload
        self.raise_error = raise_error

    def raise_for_status(self) -> None:
        if self.raise_error:
            raise self.raise_error

    def json(self):
        return self.payload


class FakeHttpClient:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.urls: list[str] = []

    def get(self, url: str, timeout: float):
        self.urls.append(url)
        return self.response


class FakeTracer:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []
        self.ended: tuple[str, str] | None = None

    def event(self, event_type: str, data: dict | None = None) -> None:
        self.events.append((event_type, data or {}))

    def end(self, status: str, reason: str = "") -> None:
        self.ended = (status, reason)

    def set_step(self, step: int) -> None:
        pass

    def save_screenshot(self, image_b64: str, label: str = "screenshot") -> str | None:
        return None


def test_think_sends_annotated_screenshot() -> None:
    import agent_vlm
    from agent_intent import TaskIntent

    fake_client = FakeClient('{"type":"done","reason":"ok"}')
    original_get_client = agent_vlm.get_client
    original_annotate = agent_vlm.annotate_candidates_for_vlm
    original_enabled = agent_vlm._ANNOTATION_ENABLED
    try:
        agent_vlm.get_client = lambda: fake_client
        agent_vlm.annotate_candidates_for_vlm = lambda image_b64, candidates: "ANNOTATED_IMAGE_B64"
        agent_vlm._ANNOTATION_ENABLED = True
        action = agent_vlm.think(
            "test task",
            "RAW_IMAGE_B64",
            "jpeg",
            100,
            100,
            [{"id": "cand_1", "source": "uia", "role": "button", "text": "OK"}],
            [],
            set(),
            TaskIntent(None, None, None, False),
            [{"id": "cand_1", "source": "uia", "role": "button", "text": "OK"}],
        )
    finally:
        agent_vlm.get_client = original_get_client
        agent_vlm.annotate_candidates_for_vlm = original_annotate
        agent_vlm._ANNOTATION_ENABLED = original_enabled

    sent_url = fake_client.completions.kwargs["messages"][1]["content"][0]["image_url"]["url"]
    second_url = fake_client.completions.kwargs["messages"][1]["content"][1]["image_url"]["url"]
    check("think returns parsed action", action["type"] == "done")
    check("think sends raw screenshot first", sent_url.endswith("RAW_IMAGE_B64"), sent_url)
    check("think sends annotated screenshot second", second_url.endswith("ANNOTATED_IMAGE_B64"), second_url)


def test_check_health() -> None:
    import agent_local

    original_client = agent_local._http_client
    try:
        fake = FakeHttpClient(FakeResponse({"status": "ok"}))
        agent_local._http_client = fake
        payload = agent_local.check_health()
        check("check_health accepts ok status", payload["status"] == "ok")
        check("check_health calls /health", fake.urls and fake.urls[0].endswith("/health"), str(fake.urls))

        agent_local._http_client = FakeHttpClient(FakeResponse({"status": "bad"}))
        try:
            agent_local.check_health()
            bad_raised = False
        except RuntimeError:
            bad_raised = True
        check("check_health rejects unhealthy status", bad_raised)

        agent_local._http_client = FakeHttpClient(FakeResponse(["not", "a", "dict"]))
        try:
            agent_local.check_health()
            invalid_raised = False
        except ValueError:
            invalid_raised = True
        check("check_health rejects invalid payload", invalid_raised)
    finally:
        agent_local._http_client = original_client


def test_cloud_fails_fast_when_local_unavailable() -> None:
    import cloud

    fake_tracer = FakeTracer()
    original_start_run = cloud.start_run
    original_check_health = cloud.check_health
    original_capture_screen_state = cloud.capture_screen_state
    try:
        cloud.start_run = lambda task: fake_tracer
        cloud.check_health = lambda: (_ for _ in ()).throw(RuntimeError("connection refused"))

        def should_not_call(*args, **kwargs):
            raise AssertionError("capture_screen_state should not be called when health fails")

        cloud.capture_screen_state = should_not_call
        cloud.run("打开记事本", max_steps=1)
    finally:
        cloud.start_run = original_start_run
        cloud.check_health = original_check_health
        cloud.capture_screen_state = original_capture_screen_state

    check("cloud ends failed run on health failure", fake_tracer.ended and fake_tracer.ended[0] == "fail", str(fake_tracer.ended))
    check(
        "cloud records local_health_failed event",
        any(event_type == "local_health_failed" for event_type, _ in fake_tracer.events),
        str(fake_tracer.events),
    )


def test_app_launch_queue() -> None:
    import agent_launch
    from agent_intent import infer_task_intent

    intent = infer_task_intent("打开记事本")
    queue: list[dict] = []
    attempted: set[str] = set()

    first = agent_launch.next_app_launch_action("打开记事本", intent, [], [], {"available": True, "process_name": "powershell.exe"}, queue, attempted)
    second = agent_launch.next_app_launch_action("打开记事本", intent, [], [], {"available": True, "process_name": "powershell.exe"}, queue, attempted)
    third = agent_launch.next_app_launch_action("打开记事本", intent, [], [], {"available": True, "process_name": "powershell.exe"}, queue, attempted)
    fourth = agent_launch.next_app_launch_action("打开记事本", intent, [], [], {"available": True, "process_name": "powershell.exe"}, queue, attempted)
    fifth = agent_launch.next_app_launch_action("打开记事本", intent, [], [], {"available": True, "process_name": "powershell.exe"}, queue, attempted)

    check("app launch queue starts with Win key", first == {"type": "key", "key": "win", "reason": "[deterministic app launch] open Windows search for 记事本"})
    check("app launch queue types mapped query", second and second.get("type") == "type" and second.get("text") == "notepad", str(second))
    check("app launch queue presses enter", third and third.get("type") == "key" and third.get("key") == "enter", str(third))
    check("app launch queue waits after enter", fourth and fourth.get("type") == "wait", str(fourth))
    check("app launch queue runs only once per app", fifth is None, str(fifth))

    queue = [{"type": "type", "text": "notepad"}]
    foreground = {"available": True, "process_name": "notepad.exe"}
    when_foreground = agent_launch.next_app_launch_action("打开记事本", intent, [], [], foreground, queue, attempted)
    check("app launch queue clears when app is foreground", when_foreground is None and queue == [], str(queue))

    check("unknown app query falls back to app name", agent_launch.launch_query("Obsidian") == "Obsidian")


def test_app_launch_env_alias() -> None:
    import os
    import agent_launch

    original = os.environ.get("APP_LAUNCH_QUERY_ALIASES")
    try:
        os.environ["APP_LAUNCH_QUERY_ALIASES"] = '{"自定义应用":"custom app"}'
        check("app launch query supports env aliases", agent_launch.launch_query("自定义应用") == "custom app")
    finally:
        if original is None:
            os.environ.pop("APP_LAUNCH_QUERY_ALIASES", None)
        else:
            os.environ["APP_LAUNCH_QUERY_ALIASES"] = original


def test_task_candidate_view_prioritizes_relevant_candidates() -> None:
    from agent_candidate_view import build_task_candidate_view
    from agent_intent import infer_task_intent

    intent = infer_task_intent("打开微信给文件传输助手发hello")
    candidates = [
        {
            "id": "noise_taskbar",
            "source": "uia",
            "role": "button",
            "text": "通知中心",
            "scope": "taskbar",
            "confidence": 1.0,
        },
        {
            "id": "target_contact",
            "source": "ocr",
            "role": "text",
            "text": "文件传输助手",
            "scope": "foreground",
            "confidence": 0.6,
        },
        {
            "id": "desktop_noise",
            "source": "uia",
            "role": "list_item",
            "text": "回收站",
            "scope": "desktop",
            "confidence": 1.0,
        },
    ]
    view = build_task_candidate_view(candidates, intent, "打开微信给文件传输助手发hello", limit=2)
    ids = [item["id"] for item in view]
    check("task candidate view keeps target first", ids[0] == "target_contact", str(ids))
    check("task candidate view caps noisy candidates", len(view) == 2, str(ids))


def test_model_cannot_pick_candidate_hidden_by_task_view() -> None:
    from agent_policy import PlanningView, pointer_outside_planning_reason

    visible = [{"id": "cand_1", "source": "uia", "role": "button", "text": "目标"}]
    hidden = {"id": "cand_2", "source": "uia", "role": "button", "text": "没发给模型"}
    view = PlanningView(visible=visible, rejected={})
    reason = pointer_outside_planning_reason({"type": "click", "candidate_id": "cand_2"}, view, visible + [hidden])
    check("hidden-but-existing candidate is rejected", reason is not None and "filtered out" in reason, str(reason))


def test_execution_result_fields() -> None:
    from agent_feedback import build_execution_result

    failed_type = build_execution_result({"type": "type", "text": "hello"}, diff_ratio=0.0, text_evidence="")
    visible_type = build_execution_result({"type": "type", "text": "hello"}, diff_ratio=0.0, text_evidence="uia:text:hello")
    changed_click = build_execution_result({"type": "click", "candidate": "button"}, diff_ratio=0.02)

    check("execution result marks failed type", failed_type.type_failed)
    check("execution result marks typed text visible", visible_type.typed_text_visible and not visible_type.type_failed)
    check("execution result marks screen changed", changed_click.changed)


def test_screen_state_refresh_reuses_or_rebuilds_candidates() -> None:
    import agent_state

    calls: list[tuple[str, bool, bool]] = []
    original_get_screenshot = agent_state.get_screenshot
    original_get_ui_tree = agent_state.get_ui_tree
    original_get_foreground_info = agent_state.get_foreground_info
    original_get_candidates = agent_state.get_candidates
    try:
        agent_state.get_screenshot = lambda: ("IMG", 100, 80, "jpeg")
        agent_state.get_ui_tree = lambda: [{"id": "ui"}]
        agent_state.get_foreground_info = lambda: {"available": True, "process_name": "notepad.exe"}

        def fake_candidates(image_b64, width, height, ui_elements, *, include_ocr, include_omniparser, foreground_info):
            calls.append((image_b64, include_ocr, include_omniparser))
            return [{"id": f"cand_{len(calls)}"}]

        agent_state.get_candidates = fake_candidates
        state = agent_state.capture_screen_state(include_ocr=True, include_visual=False, disable_visual=False)
        same = agent_state.refresh_screen_state(state, include_ocr=True, include_visual=False, disable_visual=False)
        rebuilt = agent_state.refresh_screen_state(state, include_ocr=False, include_visual=False, disable_visual=False)
    finally:
        agent_state.get_screenshot = original_get_screenshot
        agent_state.get_ui_tree = original_get_ui_tree
        agent_state.get_foreground_info = original_get_foreground_info
        agent_state.get_candidates = original_get_candidates

    check("capture_screen_state builds candidates once", len(calls) >= 1 and state.candidates[0]["id"] == "cand_1", str(calls))
    check("refresh_screen_state reuses compatible state", same is state, str(same))
    check("refresh_screen_state rebuilds when OCR flag changes", rebuilt is not state and rebuilt.candidates[0]["id"] == "cand_2", str(calls))


def main() -> int:
    test_think_sends_annotated_screenshot()
    test_check_health()
    test_cloud_fails_fast_when_local_unavailable()
    test_app_launch_queue()
    test_app_launch_env_alias()
    test_task_candidate_view_prioritizes_relevant_candidates()
    test_model_cannot_pick_candidate_hidden_by_task_view()
    test_execution_result_fields()
    test_screen_state_refresh_reuses_or_rebuilds_candidates()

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
