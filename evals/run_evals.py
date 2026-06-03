"""Eval harness: run task suite N times per task, render report.

Usage:
    .conda-env/python.exe evals/run_evals.py
    .conda-env/python.exe evals/run_evals.py --runs 1 --filter notepad
    .conda-env/python.exe evals/run_evals.py --filter wechat

Each run invokes pc_agent.cloud via subprocess, locates the resulting
.runs/<run_id>/ directory by mtime (more reliable than stdout parsing), and
tallies metrics from meta.json + events.jsonl.

Cost note: 10 tasks x 3 runs x multi-VLM-call/step -> $1-50 depending on model.
Filter to a subset and use --runs 1 for smoke tests.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS_DIR = ROOT / ".runs"
DEFAULT_TASKS = HERE / "tasks.json"
DEFAULT_PYTHON = ROOT / ".conda-env" / "python.exe"


@dataclass
class RunResult:
    task_id: str
    run_id: str | None
    status: str
    success: bool
    steps: int
    duration_sec: float
    vlm_calls: dict[str, int] = field(default_factory=dict)
    error_count: int = 0
    advisor_refutes: int = 0
    reflection_signals: dict[str, int] = field(default_factory=dict)
    done_rejections: int = 0
    subprocess_returncode: int = 0


@dataclass
class TaskAggregate:
    task_id: str
    task_text: str
    tier: str
    runs: list[RunResult] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        return sum(1 for r in self.runs if r.success) / len(self.runs) if self.runs else 0.0

    @property
    def mean_steps(self) -> float:
        return sum(r.steps for r in self.runs) / len(self.runs) if self.runs else 0.0

    @property
    def mean_duration_sec(self) -> float:
        return sum(r.duration_sec for r in self.runs) / len(self.runs) if self.runs else 0.0

    @property
    def mean_vlm_calls(self) -> float:
        if not self.runs:
            return 0.0
        return sum(sum(r.vlm_calls.values()) for r in self.runs) / len(self.runs)


def load_tasks(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def newest_run_after(start_time: float) -> str | None:
    """Find the most recent .runs/<run_id>/ created after start_time.

    More reliable than parsing stdout - pc_agent.trace suppresses run_id
    output when port 8770 is already taken by a previous run's leftover.
    """
    if not RUNS_DIR.is_dir():
        return None
    candidates = [
        p for p in RUNS_DIR.iterdir()
        if p.is_dir() and p.stat().st_mtime >= start_time - 1.0
    ]
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: p.stat().st_mtime)[-1].name


def parse_run(task_id: str, run_id: str, returncode: int) -> RunResult:
    run_dir = RUNS_DIR / run_id
    meta_path = run_dir / "meta.json"
    events_path = run_dir / "events.jsonl"

    meta: dict[str, Any] = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    status = meta.get("status") or ("crashed" if returncode != 0 else "unknown")
    steps = int(meta.get("steps", 0))
    duration = float(meta.get("duration", 0.0))

    vlm_calls = {"think": 0, "advisor": 0, "reflection": 0}
    error_count = 0
    advisor_refutes = 0
    reflection_signals: dict[str, int] = {}
    done_rejections = 0

    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = ev.get("type", "")
            if t == "vlm_request":
                vlm_calls["think"] += 1
            elif t == "advisor_request":
                vlm_calls["advisor"] += 1
            elif t == "reflection_request":
                vlm_calls["reflection"] += 1
            elif t == "action_error":
                error_count += 1
            elif t == "advisor_refuted":
                advisor_refutes += 1
            elif t == "reflection_response":
                kind = ev.get("data", {}).get("parsed", {}).get("kind", "?")
                reflection_signals[kind] = reflection_signals.get(kind, 0) + 1
            elif t == "done_rejected":
                done_rejections += 1

    return RunResult(
        task_id=task_id, run_id=run_id, status=status,
        success=(status == "done"), steps=steps, duration_sec=duration,
        vlm_calls=vlm_calls, error_count=error_count,
        advisor_refutes=advisor_refutes, reflection_signals=reflection_signals,
        done_rejections=done_rejections, subprocess_returncode=returncode,
    )


def run_one(task: dict[str, Any], python_exe: str) -> RunResult:
    started_at = time.time()
    cmd = [
        python_exe,
        "-m",
        "pc_agent.cloud",
        task["task"],
        "--max-steps",
        str(task.get("max_steps", 20)),
    ]
    timeout_sec = task.get("max_steps", 20) * 60
    returncode = 0
    try:
        proc = subprocess.run(
            cmd, cwd=str(ROOT), text=True, capture_output=True,
            timeout=timeout_sec, encoding="utf-8", errors="replace",
        )
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        returncode = -1

    run_id = newest_run_after(started_at)
    if run_id is None:
        return RunResult(
            task_id=task["id"], run_id=None, status="crashed",
            success=False, steps=0,
            duration_sec=time.time() - started_at,
            subprocess_returncode=returncode,
        )
    return parse_run(task["id"], run_id, returncode)


def render_report(aggregates: list[TaskAggregate], model: str | None) -> str:
    lines: list[str] = ["# Eval Report", ""]
    lines.append(f"Model: `{model or '(unspecified — set VLM_MODEL)'}`")
    total_runs = sum(len(a.runs) for a in aggregates)
    lines.append(f"Tasks: {len(aggregates)} • total runs: {total_runs}")
    if total_runs:
        weighted = sum(a.success_rate * len(a.runs) for a in aggregates) / total_runs
        total_calls = sum(sum(sum(r.vlm_calls.values()) for r in a.runs) for a in aggregates)
        lines.append(f"Aggregate success: **{weighted * 100:.1f}%**")
        lines.append(f"Total VLM calls (think + advisor + reflection): {total_calls}")
    lines.append("")
    lines.append("## Per-task summary")
    lines.append("")
    lines.append("| Tier | Task | Success | Mean Steps | Mean Duration | Mean VLM Calls |")
    lines.append("|------|------|---------|-----------|---------------|---------------|")
    for a in aggregates:
        passed = sum(1 for r in a.runs if r.success)
        lines.append(
            f"| {a.tier} | `{a.task_id}` | {a.success_rate * 100:.0f}% ({passed}/{len(a.runs)}) "
            f"| {a.mean_steps:.1f} | {a.mean_duration_sec:.1f}s | {a.mean_vlm_calls:.1f} |"
        )
    lines.append("")
    lines.append("## Per-run details")
    lines.append("")
    for a in aggregates:
        lines.append(f"### `{a.task_id}` — {a.task_text}")
        lines.append("")
        lines.append("| run_id | status | steps | dur | think | advisor | refl | err | refutes | done_rejects | refl_signals |")
        lines.append("|--------|--------|-------|-----|-------|---------|------|-----|---------|--------------|--------------|")
        for r in a.runs:
            calls = r.vlm_calls
            sig = ",".join(f"{k}:{v}" for k, v in r.reflection_signals.items()) or "—"
            lines.append(
                f"| `{r.run_id or '(none)'}` | {r.status} | {r.steps} | {r.duration_sec:.1f}s "
                f"| {calls.get('think', 0)} | {calls.get('advisor', 0)} | {calls.get('reflection', 0)} "
                f"| {r.error_count} | {r.advisor_refutes} | {r.done_rejections} | {sig} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run eval suite N times per task, aggregate metrics.")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS, help="path to tasks.json")
    parser.add_argument("--runs", type=int, default=3, help="runs per task")
    parser.add_argument("--filter", type=str, default=None, help="substring filter on task_id")
    parser.add_argument("--report", type=Path, default=HERE / "report.md", help="markdown output path")
    parser.add_argument("--python", type=str, default=str(DEFAULT_PYTHON), help="python executable for pc_agent.cloud")
    parser.add_argument("--cooldown", type=float, default=4.0, help="seconds between runs")
    parser.add_argument("--no-confirm", action="store_true", help="skip pre-suite confirmation")
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    if args.filter:
        tasks = [t for t in tasks if args.filter in t["id"]]
    if not tasks:
        print(f"No tasks match filter {args.filter!r}", file=sys.stderr)
        return 1

    print(f"Eval suite: {len(tasks)} tasks x {args.runs} runs = {len(tasks) * args.runs} invocations")
    print(f"Python:     {args.python}")
    print(f"Model:      {os.getenv('VLM_MODEL', '(VLM_MODEL not set; pc_agent.cloud uses default)')}")
    print(f"Report:     {args.report}")
    print(f"Cooldown:   {args.cooldown}s between runs")
    print()
    print("Tasks:")
    for t in tasks:
        marker = "[!destructive]" if t.get("destructive") else ""
        print(f"  - {t['id']:30s} ({t.get('tier', '?'):6s}) {marker} {t['task']}")
    print()

    if not args.no_confirm:
        try:
            input("Press Enter to start (Ctrl+C to abort) ...")
        except KeyboardInterrupt:
            print("\nAborted.")
            return 130

    aggregates: list[TaskAggregate] = []
    for ti, task in enumerate(tasks, 1):
        print(f"\n[{ti}/{len(tasks)}] {task['id']}: {task['task']}")
        if task.get("setup_hint"):
            print(f"  setup: {task['setup_hint']}")
        agg = TaskAggregate(task_id=task["id"], task_text=task["task"], tier=task.get("tier", "?"))
        for ri in range(1, args.runs + 1):
            print(f"  run {ri}/{args.runs} ...", end=" ", flush=True)
            t0 = time.time()
            try:
                r = run_one(task, args.python)
            except KeyboardInterrupt:
                print("\nAborted by user.")
                _emit_report(aggregates, args.report)
                return 130
            except Exception as exc:
                print(f"ERROR: {exc}")
                continue
            agg.runs.append(r)
            mark = "OK" if r.success else "X"
            print(f"{mark} status={r.status} steps={r.steps} calls={sum(r.vlm_calls.values())} ({time.time() - t0:.1f}s)")
            if ri < args.runs:
                time.sleep(args.cooldown)
        passed = sum(1 for r in agg.runs if r.success)
        print(f"  -> {passed}/{len(agg.runs)} success, mean {agg.mean_steps:.1f} steps")
        aggregates.append(agg)

    _emit_report(aggregates, args.report)
    return 0


def _emit_report(aggregates: list[TaskAggregate], report_path: Path) -> None:
    model = os.getenv("VLM_MODEL")
    md = render_report(aggregates, model)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")
    json_path = report_path.with_suffix(".json")
    json_data = [
        {
            "task_id": a.task_id,
            "task_text": a.task_text,
            "tier": a.tier,
            "success_rate": a.success_rate,
            "mean_steps": a.mean_steps,
            "mean_duration_sec": a.mean_duration_sec,
            "mean_vlm_calls": a.mean_vlm_calls,
            "runs": [asdict(r) for r in a.runs],
        }
        for a in aggregates
    ]
    json_path.write_text(json.dumps(json_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== Report: {report_path}")
    print(f"=== JSON:   {json_path}")


if __name__ == "__main__":
    sys.exit(main())
