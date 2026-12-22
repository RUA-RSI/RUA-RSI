"""The Direct baseline on the Franka station (rua_rsi.franka.direct_real), without an agent: the writing step is faked."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pytest

from rua_rsi.franka import direct_real

REPO = Path(__file__).resolve().parents[1]
TASK = REPO / "real_robot" / "franka" / "tasks" / "cube_bowl"


def _args(tmp_path: Path, io: str) -> argparse.Namespace:
    return argparse.Namespace(handover=str(TASK), out=str(tmp_path / "trial"), io=io, instruction=None, yes=True)


def test_policy_check(tmp_path):
    p = tmp_path / "policy.py"
    p.write_text("import numpy as np\nimport math\n\ndef run(robot):\n    robot.state()\n")
    assert direct_real.check_policy(p)["ok"]
    p.write_text("import os\n\ndef run(robot):\n    pass\n")
    assert not direct_real.check_policy(p)["ok"]
    p.write_text("x = 1\n")
    assert not direct_real.check_policy(p)["ok"]


def test_no_usable_program_is_a_recorded_failure(tmp_path, monkeypatch):
    def fake_write(a):
        return {"task": "cube_bowl", "policy": str(Path(a.out) / "workspace" / "policy.py"),
                "policy_check": {"ok": False, "why": "no policy.py"}, "backend": "codex", "model": "m", "minutes_limit": 20,
                "wall_s": 1.0}
    monkeypatch.setattr(direct_real, "write", fake_write)
    with pytest.raises(SystemExit) as e:
        direct_real.trial(_args(tmp_path, "sim:unused"))
    assert e.value.code == 2
    rec = json.loads((tmp_path / "trial" / "scripted.json").read_text())
    assert rec["status"] == "no_program" and rec["success"] is False and rec["steps_used"] == 0


@pytest.mark.skipif(not (TASK / "scene.xml").exists(), reason="the Franka hand-over is not in this checkout")
def test_program_runs_once_in_the_stand_in(tmp_path, monkeypatch):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("RUA_RSI_FRANKA_STATION", str(REPO / "real_robot" / "franka" / "station.json"))

    def fake_write(a):
        ws = Path(a.out) / "workspace"
        ws.mkdir(parents=True, exist_ok=True)
        (ws / "policy.py").write_text("import numpy as np\n\ndef run(robot):\n    robot.observe()\n    robot.state()\n")
        return {"task": "cube_bowl", "policy": str(ws / "policy.py"), "policy_check": direct_real.check_policy(ws / "policy.py"),
                "backend": "codex", "model": "m", "minutes_limit": 20, "wall_s": 1.0}
    monkeypatch.setattr(direct_real, "write", fake_write)
    direct_real.trial(_args(tmp_path, f"sim:{TASK}:1"))
    rec = json.loads((tmp_path / "trial" / "scripted.json").read_text())
    assert rec["mode"] == "direct" and rec["status"] == "finished", rec
    assert rec["direct"]["policy_check"]["ok"]
    assert not (tmp_path / "trial" / "workspace" / "harness.md").exists()   # Direct never sees the hand-over
