"""Offline selector timing, protocol and isolation checks; no robot, simulator or model API calls."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

from rua_rsi.se3 import select_real as selector


def test_plan_copy_ignores_recursive_and_dangling_diagnostic_links(tmp_path):
    plan = tmp_path / "plan"
    (plan / "library/skills").mkdir(parents=True)
    (plan / "library/__init__.py").write_text("")
    (plan / "library/skills/transfer.py").write_text("def run(): pass\n")
    (plan / "library/library").symlink_to("..", target_is_directory=True)
    (plan / "frames").symlink_to("missing_frames", target_is_directory=True)
    (plan / "external.py").symlink_to(tmp_path / "outside.py")
    dest = tmp_path / "frozen"
    shutil.copytree(plan, dest, ignore=selector.COPY_IGNORE)
    assert (dest / "library/__init__.py").is_file()
    assert (dest / "library/skills/transfer.py").is_file()
    assert not (dest / "library/library").is_symlink()
    assert not (dest / "frames").is_symlink()
    assert not (dest / "external.py").is_symlink()


def test_transient_success_cannot_pass_final_state_semantics():
    io = argparse.Namespace(first_success_step=10, last_check_result=False, last_check_step=20, check_error=None,
                            sim=argparse.Namespace(steps=20))
    assert selector._success_outcome(io, "finished", "any_step_v1")["success"] is True
    assert selector._success_outcome(io, "finished", "any_step_v1")["final_success"] is None
    report = selector._success_outcome(io, "finished", "final_state_v2")
    assert report["success_any_step"] is True and report["success"] is False
    io.last_check_result = True
    assert selector._success_outcome(io, "finished", "final_state_v2")["success"] is True
    io.sim.steps = 21
    assert selector._success_outcome(io, "finished", "final_state_v2")["success"] is False
    io.sim.steps = 20
    assert selector._success_outcome(io, "error", "final_state_v2")["success"] is False
    assert selector._success_outcome(io, "error", "final_state_v2")["final_success"] is False
    assert selector._success_outcome(io, "error", "final_state_v2")["terminal_check_success"] is True
    io.check_error = "checker fault"
    assert selector._success_outcome(io, "finished", "final_state_v2")["success"] is False
    del io.last_check_result
    assert selector._success_outcome(io, "finished", "final_state_v2")["final_success"] is None


def test_final_tracking_keeps_checking_after_first_success(tmp_path, monkeypatch):
    from rua_rsi.se3 import robot_real, world
    sim = argparse.Namespace(steps=0, on_step=None)
    monkeypatch.setattr(world, "make_world", lambda *a, **k: sim)
    monkeypatch.setattr(world, "WorldView", lambda s: s)
    monkeypatch.setattr(world, "_load", lambda *a: argparse.Namespace(check=lambda s: s.steps == 2))
    io = robot_real.SimIO(tmp_path / "scene.xml", tmp_path, check=tmp_path / "success.py", track_final_success=True)
    for step in (1, 2, 3):
        sim.steps = step
        sim.on_step(sim)
    assert io.first_success_step == 2
    assert io.last_check_step == 3 and io.last_check_result is False


class FakeIO:
    def __init__(self):
        self.q = [0.0]

    def read(self):
        return {"left": {"q": self.q.copy(), "g": 1.0}}

    def command(self, targets, duration_s):
        self.q = [q - 0.02 for q in targets["left"]["q"]]


def test_command_metrics_keep_estimates_separate_from_simulation():
    metrics = selector.CommandMetrics(FakeIO(), seconds_per_command=0.18)
    for q in (0.1, 0.3, 0.6):
        metrics.command({"left": {"q": [q], "g": 1.0}}, 0.1)
    report = metrics.report()
    assert report["control_command_count"] == report["completed_control_command_count"] == 3
    assert report["nominal_sim_action_s"] == pytest.approx(0.3)
    assert report["estimated_relay_action_s"] == pytest.approx(0.54)
    assert report["tracking_max_rad"] == pytest.approx(0.02)
    proxy = report["target_motion_proxy"]
    assert proxy["max_velocity_rad_s"] == pytest.approx(3)
    assert proxy["max_acceleration_rad_s2"] == pytest.approx(10)
    assert proxy["max_jerk_rad_s3"] == pytest.approx(0, abs=1e-6)
    assert "not measured hardware" in proxy["basis"]
    assert selector.CommandMetrics(FakeIO()).report()["estimated_relay_action_s"] is None


def test_speed_budget_matches_station_and_rejects_invalid_options():
    default = selector._execution_options(argparse.Namespace())
    assert default == {"speed": 1.0, "scale_budget": False, "seconds_per_command": None, "success_semantics": "any_step_v1"}
    assert selector._scaled_budget(101, default) == 101
    slow = selector._execution_options(argparse.Namespace(speed=0.5, scale_budget=True, seconds_per_command=0.18))
    assert selector._scaled_budget(101, slow) == 202
    for bad in (0, -1, float("nan"), 1.1):
        with pytest.raises(ValueError):
            selector._execution_options(argparse.Namespace(speed=bad))
    with pytest.raises(ValueError):
        selector._execution_options(argparse.Namespace(seconds_per_command=0))


def test_evaluator_uses_scaled_adapter_and_reports_execution(tmp_path, monkeypatch, capsys):
    constructed = {}

    class SimIO(FakeIO):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.first_success_step = self.check_error = None
            self.sim = argparse.Namespace(model=argparse.Namespace(nq=14, nv=14, nbody=20, ngeom=30))

    class Robot:
        def __init__(self, io, top, budget, *, speed):
            self.io, self.steps = io, 0
            constructed.update(budget=budget, speed=speed)
        def step(self):
            self.io.command({"left": {"q": [0.1], "g": 1.0}}, 0.05)
            self.steps += 1

    fake = types.ModuleType("rua_rsi.se3.robot_real")
    fake.SE3Robot, fake.SimIO = Robot, SimIO
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    plan = tmp_path / "plan"
    (plan / "frames").mkdir(parents=True)
    (plan / "frames/topdown_t0_calib.json").write_text("{}")
    (plan / "test_plan.py").write_text("def run(robot):\n    robot.step()\n")
    task = tmp_path / "task.json"
    task.write_text('{"max_steps":100}')
    a = argparse.Namespace(plan=str(plan), world=None, task_json=str(task), judge="own", seed="none",
                           speed=0.5, scale_budget=True, seconds_per_command=0.18)
    cwd, path = os.getcwd(), sys.path.copy()
    try:
        selector._evaluate_one(a)
    finally:
        os.chdir(cwd)
        sys.path[:] = path
    report = json.loads(capsys.readouterr().out.removeprefix("RESULT "))
    assert constructed == {"budget": 200, "speed": 0.5}
    assert report["original_budget"] == 100 and report["budget"] == 200
    assert report["nominal_sim_action_s"] == 0.05 and report["estimated_relay_action_s"] == 0.18
    assert report["control_command_count"] == report["steps"] == 1
    assert report["sim_model_counts"]["ngeom"] == 30
    assert report["policy_wall_s"] >= 0


def _case(tmp_path):
    return argparse.Namespace(plan=str(tmp_path / "plan"), world=str(tmp_path / "world"),
                              task_json=str(tmp_path / "task" / "task.json"), judge="twin:hanoi", seed="none",
                              speed=0.5, scale_budget=True, seconds_per_command=0.18)


def test_sandbox_read_only_inputs_and_no_credentials(tmp_path, monkeypatch):
    from rua_rsi.sandbox import SandboxSpec

    captured = {}

    class FakeSandbox:
        def available(self): return True
        def prefix(self, ws, **kwargs):
            captured["workspace"] = ws
            assert ws.is_dir()
            captured.update(kwargs)
            return ["bwrap", "--"]

    sandbox = FakeSandbox()
    monkeypatch.setattr(SandboxSpec, "default", classmethod(lambda cls: sandbox))
    for key in ("AWS_SECRET_ACCESS_KEY", "AWS_BEARER_TOKEN_BEDROCK", "GEMINI_API_KEY", "CODEX_HOME", "UNLISTED_SECRET"):
        monkeypatch.setenv(key, "private-value")

    def run(cmd, **kwargs):
        captured["cmd"], captured["env"] = cmd, kwargs["env"]
        assert "private-value" not in kwargs["env"].values()
        return subprocess.CompletedProcess(cmd, 0, "RESULT {}\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    selector._sandboxed_evaluation(_case(tmp_path))
    assert "--unshare-net" in captured["cmd"]
    assert "rw_binds" not in captured
    assert (str(tmp_path / "plan"), str(tmp_path / "plan")) in captured["ro_binds"]
    assert (str(tmp_path / "world"), str(tmp_path / "world")) in captured["ro_binds"]
    assert (str(tmp_path / "task"), str(tmp_path / "task")) in captured["ro_binds"]
    assert any(src.endswith("/se3/hidden") for src, _ in captured["ro_binds"])
    assert all(not p.endswith(("/.local", "/.codex/packages")) for p in sandbox.expose_ro)
    payload = json.loads(captured["cmd"][-1])
    assert payload["speed"] == 0.5 and payload["scale_budget"]
    assert payload["seconds_per_command"] == 0.18


def test_missing_sandbox_never_runs_a_plan(tmp_path, monkeypatch):
    from rua_rsi.sandbox import SandboxSpec
    monkeypatch.setattr(SandboxSpec, "default", classmethod(lambda cls: argparse.Namespace(available=lambda: False)))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must not launch unsandboxed"))
    with pytest.raises(RuntimeError, match="never evaluated without a sandbox"):
        selector._sandboxed_evaluation(_case(tmp_path))


def _runs(tmp_path):
    root = tmp_path / "runs"
    ws = root / "hanoi_candidate" / "workspace"
    ws.mkdir(parents=True)
    for name in selector.NEEDED:
        (ws / name).write_text("")
    (ws.parent / "result.json").write_text(json.dumps({"task": "hanoi"}))
    return root


def test_run_and_one_forward_execution_options(tmp_path, monkeypatch):
    from rua_rsi.sandbox import SandboxSpec
    monkeypatch.setattr(SandboxSpec, "default", classmethod(lambda cls: argparse.Namespace(available=lambda: True)))
    cases = []

    def evaluate(a, **kwargs):
        cases.append(a)
        return subprocess.CompletedProcess([], 0, 'RESULT {"status":"finished","success":false,"steps":1}\n', "")

    monkeypatch.setattr(selector, "_sandboxed_evaluation", evaluate)
    flags = ["--speed", "0.5", "--scale-budget", "--seconds-per-command", "0.18"]
    root = _runs(tmp_path)
    selector.main(["run", "--roots", str(root), "--task-root", str(tmp_path / "tasks"),
                   "--out", str(tmp_path / "out"), "--jobs", "1", "--no-cross", *flags])
    assert len(cases) == 5
    assert all(c.speed == 0.5 and c.scale_budget and c.seconds_per_command == 0.18 for c in cases)
    selector.main(["one", "--plan", str(root / "hanoi_candidate" / "workspace"),
                   "--task-json", str(tmp_path / "tasks/hanoi/task.json"), *flags])
    assert cases[-1].speed == 0.5 and cases[-1].scale_budget
    rows = [json.loads(l) for l in (tmp_path / "out/results.jsonl").read_text().splitlines()]
    assert all(r["speed"] == 0.5 and r["seconds_per_command"] == 0.18 for r in rows)


def test_resume_legacy_defaults_but_rejects_mixed_protocol(tmp_path, monkeypatch):
    from rua_rsi.sandbox import SandboxSpec
    monkeypatch.setattr(SandboxSpec, "default", classmethod(lambda cls: argparse.Namespace(available=lambda: True)))
    root = _runs(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    rows = [{"kind": "own", "task": "hanoi", "plan_run": "hanoi_candidate@runs", "world_run": "hanoi_candidate@runs",
             "seed": None if seed == "none" else int(seed), "success": False} for seed in ("none", "1", "2", "3")]
    rows.append({**rows[0], "kind": "twin"})
    original = "".join(json.dumps(r) + "\n" for r in rows)
    (out / "results.jsonl").write_text(original)
    monkeypatch.setattr(selector, "_sandboxed_evaluation", lambda *a, **k: pytest.fail("all legacy default cases already done"))
    args = ["run", "--roots", str(root), "--task-root", str(tmp_path / "tasks"), "--out", str(out)]
    selector.main(args)
    assert (out / "results.jsonl").read_text() == original
    with pytest.raises(ValueError, match="different speed/budget/timing"):
        selector.main([*args, "--speed", "0.5"])
