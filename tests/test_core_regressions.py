r"""Regression tests for core agent wiring.

Run: .\.conda-env\python.exe tests\test_core_regressions.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path
from types import SimpleNamespace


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
    from pc_agent import vlm
    from pc_agent.intent import TaskIntent

    fake_client = FakeClient('{"type":"done","reason":"ok"}')
    original_get_client = vlm.get_client
    original_annotate = vlm.annotate_candidates_for_vlm
    original_enabled = vlm._ANNOTATION_ENABLED
    try:
        vlm.get_client = lambda: fake_client
        vlm.annotate_candidates_for_vlm = lambda image_b64, candidates: "ANNOTATED_IMAGE_B64"
        vlm._ANNOTATION_ENABLED = True
        action = vlm.think(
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
        vlm.get_client = original_get_client
        vlm.annotate_candidates_for_vlm = original_annotate
        vlm._ANNOTATION_ENABLED = original_enabled

    sent_url = fake_client.completions.kwargs["messages"][1]["content"][0]["image_url"]["url"]
    second_url = fake_client.completions.kwargs["messages"][1]["content"][1]["image_url"]["url"]
    check("think returns parsed action", action["type"] == "done")
    check("think sends raw screenshot first", sent_url.endswith("RAW_IMAGE_B64"), sent_url)
    check("think sends annotated screenshot second", second_url.endswith("ANNOTATED_IMAGE_B64"), second_url)


def test_check_health() -> None:
    from pc_agent import local_client

    original_client = local_client._http_client
    try:
        fake = FakeHttpClient(FakeResponse({"status": "ok"}))
        local_client._http_client = fake
        payload = local_client.check_health()
        check("check_health accepts ok status", payload["status"] == "ok")
        check("check_health calls /health", fake.urls and fake.urls[0].endswith("/health"), str(fake.urls))

        local_client._http_client = FakeHttpClient(FakeResponse({"status": "bad"}))
        try:
            local_client.check_health()
            bad_raised = False
        except RuntimeError:
            bad_raised = True
        check("check_health rejects unhealthy status", bad_raised)

        local_client._http_client = FakeHttpClient(FakeResponse(["not", "a", "dict"]))
        try:
            local_client.check_health()
            invalid_raised = False
        except ValueError:
            invalid_raised = True
        check("check_health rejects invalid payload", invalid_raised)
    finally:
        local_client._http_client = original_client


def test_cloud_fails_fast_when_local_unavailable() -> None:
    from pc_agent import cloud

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
    from pc_agent import launch
    from pc_agent.intent import infer_task_intent

    intent = infer_task_intent("打开记事本")
    queue: list[dict] = []
    attempted: set[str] = set()

    first = launch.next_app_launch_action("打开记事本", intent, [], [], {"available": True, "process_name": "powershell.exe"}, queue, attempted)
    second = launch.next_app_launch_action("打开记事本", intent, [], [], {"available": True, "process_name": "powershell.exe"}, queue, attempted)
    third = launch.next_app_launch_action("打开记事本", intent, [], [], {"available": True, "process_name": "powershell.exe"}, queue, attempted)
    fourth = launch.next_app_launch_action("打开记事本", intent, [], [], {"available": True, "process_name": "powershell.exe"}, queue, attempted)
    fifth = launch.next_app_launch_action("打开记事本", intent, [], [], {"available": True, "process_name": "powershell.exe"}, queue, attempted)

    check("app launch queue starts with Win key", first == {"type": "key", "key": "win", "reason": "[deterministic app launch] open Windows search for 记事本"})
    check("app launch queue types mapped query", second and second.get("type") == "type" and second.get("text") == "notepad", str(second))
    check("app launch queue presses enter", third and third.get("type") == "key" and third.get("key") == "enter", str(third))
    check("app launch queue waits after enter", fourth and fourth.get("type") == "wait", str(fourth))
    check("app launch queue runs only once per app", fifth is None, str(fifth))

    queue = [{"type": "type", "text": "notepad"}]
    foreground = {"available": True, "process_name": "notepad.exe"}
    when_foreground = launch.next_app_launch_action("打开记事本", intent, [], [], foreground, queue, attempted)
    check("app launch queue clears when app is foreground", when_foreground is None and queue == [], str(queue))

    check("unknown app query falls back to app name", launch.launch_query("Obsidian") == "Obsidian")


def test_app_launch_env_alias() -> None:
    import os
    from pc_agent import launch

    original = os.environ.get("APP_LAUNCH_QUERY_ALIASES")
    try:
        os.environ["APP_LAUNCH_QUERY_ALIASES"] = '{"自定义应用":"custom app"}'
        check("app launch query supports env aliases", launch.launch_query("自定义应用") == "custom app")
    finally:
        if original is None:
            os.environ.pop("APP_LAUNCH_QUERY_ALIASES", None)
        else:
            os.environ["APP_LAUNCH_QUERY_ALIASES"] = original


def test_task_candidate_view_prioritizes_relevant_candidates() -> None:
    from pc_agent.candidate_view import build_task_candidate_view
    from pc_agent.intent import infer_task_intent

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
    from pc_agent.policy import PlanningView, pointer_outside_planning_reason

    visible = [{"id": "cand_1", "source": "uia", "role": "button", "text": "目标"}]
    hidden = {"id": "cand_2", "source": "uia", "role": "button", "text": "没发给模型"}
    view = PlanningView(visible=visible, rejected={})
    reason = pointer_outside_planning_reason({"type": "click", "candidate_id": "cand_2"}, view, visible + [hidden])
    check("hidden-but-existing candidate is rejected", reason is not None and "filtered out" in reason, str(reason))


def test_ground_action_is_model_only() -> None:
    from pc_agent.actions import ActionValidationError, validate_action, validate_model_action

    action = validate_model_action({"type": "ground", "target": "Send button", "reason": "visible but missing"})
    check("model accepts ground action", action["type"] == "ground" and action["pointer_type"] == "click", str(action))

    try:
        validate_action(action)
        executor_rejected = False
    except ActionValidationError:
        executor_rejected = True
    check("executor rejects ground action", executor_rejected)

    try:
        validate_model_action({"type": "ground", "target": "Send button", "x": 10})
        raw_coord_rejected = False
    except ActionValidationError:
        raw_coord_rejected = True
    check("ground rejects raw coordinates", raw_coord_rejected)


def test_grounding_response_builds_temporary_candidate() -> None:
    from pc_agent.grounding import candidate_from_grounding_response, next_ground_candidate_id

    candidate = candidate_from_grounding_response(
        {"found": True, "bbox": [0.1, 0.2, 0.3, 0.4], "confidence": 0.8, "reason": "visible"},
        target="Send button",
        width=200,
        height=100,
        candidate_id="cand_ground_1",
    )
    check("grounding builds candidate from normalized bbox", candidate is not None and candidate["center"] == {"x": 40, "y": 30}, str(candidate))
    check("grounding candidate source is explicit", candidate is not None and candidate["source"] == "grounding", str(candidate))

    point_candidate = candidate_from_grounding_response(
        {"found": True, "point": {"x": 0.5, "y": 0.5}, "confidence": 0.9},
        target="center target",
        width=200,
        height=100,
        candidate_id="cand_ground_2",
    )
    check("grounding builds candidate from normalized point", point_candidate is not None and point_candidate["center"] == {"x": 100, "y": 50}, str(point_candidate))
    check("grounding rejects low confidence", candidate_from_grounding_response({"found": True, "bbox": [1, 2, 10, 20], "confidence": 0.1}, target="x", width=100, height=100, candidate_id="cand_ground_3") is None)
    check("grounding candidate ids are namespaced", next_ground_candidate_id([{"id": "cand_4"}, {"id": "cand_ground_2"}]) == "cand_ground_3")


def test_cloud_converts_ground_to_pointer_candidate() -> None:
    from pc_agent import cloud

    fake_tracer = FakeTracer()
    original_ground = cloud.ground_visible_target
    original_get_client = cloud._get_vlm_client
    original_enabled = cloud.ACTIVE_GROUNDING_ENABLED
    try:
        cloud.ACTIVE_GROUNDING_ENABLED = True
        cloud._get_vlm_client = lambda: object()

        def fake_ground_visible_target(**kwargs):
            return {
                "id": kwargs["candidate_id"],
                "source": "grounding",
                "role": "visual_target",
                "text": kwargs["target"],
                "bbox": {"x1": 10, "y1": 20, "x2": 30, "y2": 40},
                "center": {"x": 20, "y": 30},
                "enabled": True,
                "confidence": 0.9,
            }

        cloud.ground_visible_target = fake_ground_visible_target
        result = cloud.try_active_grounding_action(
            {"type": "ground", "target": "Send button", "pointer_type": "double_click", "reason": "missing from candidates"},
            image_b64="IMG",
            fmt="jpeg",
            width=100,
            height=80,
            candidates=[{"id": "cand_1", "source": "uia", "role": "button", "text": "Other"}],
            planning_candidates=[],
            tracer=fake_tracer,
        )
    finally:
        cloud.ground_visible_target = original_ground
        cloud._get_vlm_client = original_get_client
        cloud.ACTIVE_GROUNDING_ENABLED = original_enabled

    action, candidates, planning_candidates = result if result is not None else ({}, [], [])
    check("cloud converts ground to pointer action", action.get("type") == "double_click" and action.get("candidate_id") == "cand_ground_1", str(action))
    check("cloud appends grounded candidate to all pools", len(candidates) == 2 and planning_candidates and planning_candidates[-1]["source"] == "grounding", str((candidates, planning_candidates)))
    check("cloud traces active grounding response", any(event_type == "active_grounding_response" and data.get("found") for event_type, data in fake_tracer.events), str(fake_tracer.events))


def test_execution_result_fields() -> None:
    from pc_agent.feedback import build_execution_result

    failed_type = build_execution_result({"type": "type", "text": "hello"}, diff_ratio=0.0, text_evidence="")
    visible_type = build_execution_result({"type": "type", "text": "hello"}, diff_ratio=0.0, text_evidence="uia:text:hello")
    changed_click = build_execution_result({"type": "click", "candidate": "button"}, diff_ratio=0.02)

    check("execution result marks failed type", failed_type.type_failed)
    check("execution result marks typed text visible", visible_type.typed_text_visible and not visible_type.type_failed)
    check("execution result marks screen changed", changed_click.changed)


def test_screen_state_refresh_reuses_or_rebuilds_candidates() -> None:
    from pc_agent import state

    calls: list[tuple[str, bool, bool]] = []
    original_get_screenshot = state.get_screenshot
    original_get_ui_tree = state.get_ui_tree
    original_get_foreground_info = state.get_foreground_info
    original_get_candidates = state.get_candidates
    try:
        state.get_screenshot = lambda: ("IMG", 100, 80, "jpeg")
        state.get_ui_tree = lambda: [{"id": "ui"}]
        state.get_foreground_info = lambda: {"available": True, "process_name": "notepad.exe"}

        def fake_candidates(image_b64, width, height, ui_elements, *, include_ocr, include_omniparser, foreground_info):
            calls.append((image_b64, include_ocr, include_omniparser))
            return [{"id": f"cand_{len(calls)}"}]

        state.get_candidates = fake_candidates
        screen_state = state.capture_screen_state(include_ocr=True, include_visual=False, disable_visual=False)
        same = state.refresh_screen_state(screen_state, include_ocr=True, include_visual=False, disable_visual=False)
        rebuilt = state.refresh_screen_state(screen_state, include_ocr=False, include_visual=False, disable_visual=False)
    finally:
        state.get_screenshot = original_get_screenshot
        state.get_ui_tree = original_get_ui_tree
        state.get_foreground_info = original_get_foreground_info
        state.get_candidates = original_get_candidates

    check("capture_screen_state builds candidates once", len(calls) >= 1 and screen_state.candidates[0]["id"] == "cand_1", str(calls))
    check("refresh_screen_state reuses compatible state", same is screen_state, str(same))
    check("refresh_screen_state rebuilds when OCR flag changes", rebuilt is not screen_state and rebuilt.candidates[0]["id"] == "cand_2", str(calls))


def main() -> int:
    test_think_sends_annotated_screenshot()
    test_check_health()
    test_cloud_fails_fast_when_local_unavailable()
    test_app_launch_queue()
    test_app_launch_env_alias()
    test_task_candidate_view_prioritizes_relevant_candidates()
    test_model_cannot_pick_candidate_hidden_by_task_view()
    test_ground_action_is_model_only()
    test_grounding_response_builds_temporary_candidate()
    test_cloud_converts_ground_to_pointer_candidate()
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
