"""Tests that need no simulator and no model credentials."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest

from rua_rsi.backends import BackendError, get_backend
from rua_rsi.harness.run_policy import check_policy_source
from rua_rsi.harness.workspace import render_prompt
from rua_rsi.perception import make_calib, pixel_to_world, point_cloud, world_to_pixel


def _fake_cli(tmp: Path, name: str, stdout_lines: list[dict], last_message: str | None = None) -> Path:
    """A stand-in binary that records argv/env and prints a JSON event stream."""
    script = tmp / name
    payload = "\n".join(json.dumps(x) for x in stdout_lines)
    lm = ""
    if last_message is not None:
        lm = (
            'out=""; prev=""; for a in "$@"; do if [ "$prev" = "-o" ]; then out="$a"; fi; prev="$a"; done; '
            f'[ -n "$out" ] && printf %s {json.dumps(last_message)} > "$out"\n'
        )
    script.write_text(
        "#!/usr/bin/env bash\n"
        f'printf "%s\\n" "$@" > "{tmp}/{name}.argv"\n'
        f'env > "{tmp}/{name}.env"\n'
        f'cat > "{tmp}/{name}.stdin"\n'
        f"{lm}"
        f"cat <<'EOF'\n{payload}\nEOF\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def test_codex_subscription_command_and_parse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "codexhome"
    home.mkdir()
    (home / "auth.json").write_text("{}")
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-be-removed")
    events = [
        {"type": "thread.started", "thread_id": "th_1"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "hi"}},
        {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 3}},
    ]
    binp = _fake_cli(tmp_path, "codex", events, last_message="OK")
    be = get_backend("codex", auth="subscription", model="gpt-x", binary=str(binp))
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    res = be.run("PROMPT", tmp_path / "ws", images=[img])
    assert res.ok and res.final_message == "OK" and res.session_id == "th_1"
    assert res.usage == {"input_tokens": 10, "output_tokens": 3}
    argv = (tmp_path / "codex.argv").read_text().split("\n")
    assert argv[:2] == ["exec", "--json"] and "-m" in argv and "--ignore-user-config" in argv
    assert argv[argv.index("-i") + 1] == str(img)
    assert (tmp_path / "codex.stdin").read_text() == "PROMPT"
    env = (tmp_path / "codex.env").read_text()
    assert "OPENAI_API_KEY" not in env and "CODEX_API_KEY" not in env


def test_codex_api_key_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(BackendError):
        get_backend("codex", auth="api_key").build_env()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    env = get_backend("codex", auth="api_key").build_env()
    assert env["CODEX_API_KEY"] == "sk-test"


def test_claude_subscription_isolated_from_bedrock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUA_RSI_CLAUDE_HOME", str(tmp_path / "claudehome"))
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-be-removed")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    with pytest.raises(BackendError):
        get_backend("claude", auth="subscription").build_env()
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "tok")
    events = [
        {"type": "system", "subtype": "init", "session_id": "s1", "model": "m"},
        {"type": "result", "subtype": "success", "is_error": False, "result": "OK", "session_id": "s1",
         "total_cost_usd": 0.01, "usage": {"input_tokens": 5}, "num_turns": 1},
    ]
    binp = _fake_cli(tmp_path, "claude", events)
    be = get_backend("claude", auth="subscription", binary=str(binp))
    be._version = (2, 1, 281)
    res = be.run("PROMPT", tmp_path / "ws")
    assert res.ok and res.final_message == "OK" and res.cost_usd == 0.01
    env = (tmp_path / "claude.env").read_text()
    assert "CLAUDE_CODE_USE_BEDROCK" not in env and "ANTHROPIC_API_KEY" not in env
    assert f"CLAUDE_CONFIG_DIR={tmp_path / 'claudehome'}" in env
    argv = (tmp_path / "claude.argv").read_text().split("\n")
    assert "--permission-prompts" in argv and "--bare" not in argv


def test_claude_api_key_uses_bare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUA_RSI_CLAUDE_HOME", str(tmp_path / "h"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    be = get_backend("claude", auth="api_key")
    be._version = (2, 1, 200)
    cmd = be.build_command(tmp_path, [], tmp_path / "lm.txt")
    assert "--bare" in cmd and "--permission-prompts" not in cmd
    assert be.build_env()["ANTHROPIC_API_KEY"] == "sk-ant"


def test_camera_roundtrip() -> None:
    # camera 1 m above the origin looking straight down (MuJoCo: looks along -z of its frame)
    calib = make_calib(256, 256, 45.0, [0.0, 0.0, 1.0], np.eye(3))
    p = np.array([0.1, -0.05, 0.2])
    u, v, d = world_to_pixel(calib, p)
    assert d == pytest.approx(0.8)
    assert u > calib["cx"] and v > calib["cy"]  # +x right, -y down in the image
    assert np.allclose(pixel_to_world(calib, u, v, d), p)
    depth = np.full((256, 256), 0.8, dtype=np.float32)
    pts = point_cloud(calib, depth, stride=16)
    assert np.allclose(pts[:, 2], 0.2)


def test_policy_guard() -> None:
    assert check_policy_source("import numpy as np\ndef run(robot):\n    robot.wait(1)\n") == []
    assert any("forbidden import" in p for p in check_policy_source("import libero\ndef run(robot): pass\n"))
    assert any("forbidden import" in p for p in check_policy_source("from mujoco import MjModel\ndef run(robot): pass\n"))
    assert any("run(robot)" in p for p in check_policy_source("x = 1\n"))


def test_prompt_render() -> None:
    txt = render_prompt("rsi_evolve", "put the bowl on the plate", 280, 20)
    assert '"put the bowl on the plate"' in txt and "280" in txt and "{" + "instruction}" not in txt
    assert "rua_rsi.world.init" in txt
    assert "rua_rsi.world.init" not in render_prompt("direct", "x", 1, 1)

def test_batch_expand_argv_and_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import yaml

    from rua_rsi import batch

    spec = {
        "name": "t",
        "defaults": {"suite": "libero_object", "auth": "subscription"},
        "limits": {"claude": 1},
        "jobs": [
            {"name": "a", "backend": "codex", "model": "m1", "mode": "direct", "img_hw": 512, "task": 0},
            {"name": "b", "backend": "claude", "mode": "world", "tasks": "0-1", "inits": [0, 1]},
        ],
    }
    jobs = batch.expand_jobs(spec)
    assert [j["name"] for j in jobs] == ["a", "b_t0_i0", "b_t0_i1", "b_t1_i0", "b_t1_i1"]
    assert jobs[4]["task"] == 1 and jobs[4]["init"] == 1
    argv = batch.job_argv(jobs[0], tmp_path)
    assert argv[3] == "run" and argv[argv.index("--img-hw") + 1] == "512" and argv[argv.index("--model") + 1] == "m1"
    assert batch.parse_gpus("0-2,5") == ["0", "1", "2", "5"]

    def fake_argv(job, runs_root):
        code = (
            "import json, os, pathlib, time; d = pathlib.Path(%r) / 'x'; d.mkdir(parents=True, exist_ok=True); time.sleep(0.3);"
            "json.dump({'status': 'finished', 'success': False, 'steps_used': 10, 'agent': {'model': 'mm'},"
            " 'ground_truth_t0': {'can': [0, 0, 0], 'box': [1, 1, 1]},"
            " 'ground_truth_end': {'can': [0.1, 0, 0], 'box': [1, 1, 1]},"
            " 'goal_eval': {'target_correct': True}, 'gpu': os.environ['CUDA_VISIBLE_DEVICES']},"
            " open(d / 'result.json', 'w'))" % str(runs_root)
        )
        return [sys.executable, "-c", code]

    monkeypatch.setattr(batch, "job_argv", fake_argv)
    spec_p = tmp_path / "spec.yaml"
    spec_p.write_text(yaml.safe_dump(spec))
    rows = batch.run_batch(spec_p, ["3", "4"], tmp_path / "out", jobs_per_gpu=2, poll_s=0.05)
    assert [r["name"] for r in rows] == [j["name"] for j in jobs]
    assert all(r["moved"] == ["can"] and r["target_correct"] is True for r in rows)
    assert {r["gpu"] for r in rows} <= {"3", "4"}
    md = (tmp_path / "out" / "summary.md").read_text()
    assert "## By model and mode" in md and "| mm | world | 4 |" in md


def test_goal_and_world_metrics(tmp_path: Path) -> None:
    from rua_rsi import metrics

    gt = {"alphabet_soup_1": [-0.12, -0.24, 0.04], "tomato_sauce_1": [0.15, 0.03, 0.04], "basket_1": [0.015, 0.25, 0.0]}
    goal_info = {"goal_state": [["in", "alphabet_soup_1", "basket_1_contain_region"]]}
    good = {"targets": [{"name": "alphabet soup", "xyz": [-0.11, -0.235, 0.04]}], "destination": {"name": "basket", "xyz": [0.02, 0.25, 0.05]}}
    bad = {"targets": [{"name": "alphabet soup", "xyz": [0.15, 0.03, 0.04]}], "destination": {"name": "basket", "xyz": [0.02, 0.25, 0.05]}}
    g1, g2 = metrics.eval_goal(good, gt, goal_info), metrics.eval_goal(bad, gt, goal_info)
    assert g1["true_targets"] == ["alphabet_soup_1"] and g1["true_destinations"] == ["basket_1"]
    assert g1["target_correct"] and g1["destination_correct"]
    assert not g2["target_correct"] and g2["agent_targets"][0]["nearest_true_object"] == "tomato_sauce_1"
    assert metrics.eval_goal(None, gt, goal_info)["target_correct"] is None

    xml = """<mujoco><worldbody>
      <body name="table" pos="0 0 -0.02"><geom type="box" size="0.5 0.5 0.02"/></body>
      <body name="alphabet_soup" pos="0.15 0.03 0.04"><freejoint/><geom type="cylinder" size="0.03 0.04"/></body>
      <body name="other_can" pos="-0.12 -0.24 0.04"><freejoint/><geom type="cylinder" size="0.03 0.04"/></body>
      <body name="basket" pos="0.02 0.25 0.0"><geom type="box" size="0.08 0.08 0.01"/></body>
    </worldbody></mujoco>"""
    (tmp_path / "world.xml").write_text(xml)
    w = metrics.eval_world(tmp_path / "world.xml", gt, goal_info, bad)
    assert w["n_world_objects"] == 3 and w["n_matched"] == 3 and w["coverage"] == 1.0
    assert w["true_target_modeled"] is True
    assert w["agent_target_body"] == "alphabet_soup" and w["agent_target_body_is"] == "tomato_sauce_1"
    assert w["world_goal_correct"] is False


def test_codex_disables_user_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "codexhome"
    (home / "skills" / "my-skill").mkdir(parents=True)
    (home / "skills" / "my-skill" / "SKILL.md").write_text("x")
    (home / "skills" / ".system" / "imagegen").mkdir(parents=True)
    (home / "skills" / ".system" / "imagegen" / "SKILL.md").write_text("x")
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path))
    cmd = get_backend("codex").build_command(tmp_path, [], tmp_path / "lm.txt")
    cfg = [cmd[i + 1] for i, c in enumerate(cmd) if c == "-c" and cmd[i + 1].startswith("skills.config")]
    assert cfg == [f'skills.config=[{{path="{home}/skills/my-skill/SKILL.md",enabled=false}}]']
    assert "skills.config" not in " ".join(get_backend("codex", disable_user_skills=False).build_command(tmp_path, [], tmp_path / "x"))


def test_audit_patterns() -> None:
    from rua_rsi.loop import LEAK_PATTERNS

    assert LEAK_PATTERNS.search("cat /opt/x/LIBERO/libero/libero/bddl_files/a.bddl")
    assert LEAK_PATTERNS.search("python -c 'import robosuite'")
    assert LEAK_PATTERNS.search("cat ../keys/admin.key")
    assert not LEAK_PATTERNS.search("# Task: pick up soup (looks like a LIBERO scene)")


def test_audit_ignores_own_workspace(tmp_path: Path) -> None:
    from rua_rsi.loop import audit_agent_log

    ws = "/data/runs/libero_object_t0_i0/claude_direct/workspace"
    log = tmp_path / "ev.jsonl"
    log.write_text(
        json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read", "input": {"file_path": ws + "/frames/a.png"}}]}}) + "\n"
        + json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "cat /opt/LIBERO/libero/bddl_files/x.bddl"}}]}}) + "\n"
        + json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "curl -s https://raw.githubusercontent.com/x/y"}}]}}) + "\n"
    )
    hits = audit_agent_log([log], [ws])
    assert len(hits) == 2 and "bddl" in hits[0] and "curl" in hits[1]


def test_sandbox_prefix_hides_and_exposes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rua_rsi.sandbox import SandboxSpec

    spec = SandboxSpec(hide=["/opt", "/home", "/tmp"], expose_ro=["/opt/venv", "/home/u/.local"], home="/home/u")
    monkeypatch.setattr(SandboxSpec, "available", lambda self: True)
    cmd = spec.prefix(tmp_path, rw_binds=[("/host/cfg", "/home/u/.cfg")], ro_binds=[("/tmp/s.sock", "/tmp/reality.sock")])
    s = " ".join(cmd)
    assert cmd[0] == "bwrap" and cmd[-1] == "--"
    assert "--ro-bind / /" not in s and "--ro-bind /usr /usr" in s
    # hide before re-expose, workspace mounted at /workspace and used as cwd
    assert s.index("--tmpfs /opt") < s.index("--ro-bind /opt/venv /opt/venv")
    assert f"--bind {tmp_path} /workspace --chdir /workspace" in s
    assert "--ro-bind /tmp/s.sock /tmp/reality.sock" in s and "--bind /host/cfg /home/u/.cfg" in s
    assert "--unshare-net" in s  # policy / practice runs: no network
    cli = " ".join(spec.prefix(tmp_path, network=True))
    assert "--unshare-net" not in cli  # the agent CLI needs the model API
    assert "--tmpfs /run/user" in s or not Path("/run/user").is_dir()
    assert "--unsetenv XDG_RUNTIME_DIR" in s and "--unsetenv DBUS_SESSION_BUS_ADDRESS" in s


def test_transient_error_is_resumed(tmp_path):
    """A 429 in the first attempt -> wait, then continue the same session; times are kept apart."""
    import os
    import sys

    from rua_rsi.backends.base import AgentBackend, is_transient, json_lines

    script = tmp_path / "fake_agent.py"
    script.write_text(
        "import json, os, sys\n"
        "n = int(open('n.txt').read()) if os.path.exists('n.txt') else 0\n"
        "open('n.txt', 'w').write(str(n + 1))\n"
        "prompt = sys.stdin.read()\n"
        "print(json.dumps({'type': 'step'}))\n"
        "if n == 0:\n"
        "    print(json.dumps({'type': 'error', 'message': 'exceeded retry limit, last status: 429 Too Many Requests'}))\n"
        "    sys.exit(1)\n"
        "print(json.dumps({'type': 'done', 'text': 'resumed' if '--resume' in sys.argv else 'fresh', 'prompt': prompt}))\n"
    )

    class Fake(AgentBackend):
        name, binary = "fake", sys.executable

        def build_command(self, workdir, images, last):
            return [sys.executable, str(script)]

        def build_resume_command(self, sid, workdir, last):
            return [sys.executable, str(script), "--resume", sid]

        def build_env(self, sandboxed=False):
            return dict(os.environ)

        def made_progress(self, lines):
            return any(e.get("type") == "step" for e in json_lines(lines))

        def parse_events(self, lines, last):
            out = {"session_id": "s1", "usage": {"tokens": 10}}
            for e in json_lines(lines):
                if e["type"] == "error":
                    out.update(is_error=True, error=e["message"])
                if e["type"] == "done":
                    out["final_message"] = e["text"]
            return out

    assert is_transient("exceeded retry limit, last status: 429 Too Many Requests")
    assert not is_transient("timeout after 1200s") and not is_transient(None)
    res = Fake(timeout_s=60, backoff_s=0.05).run("do the task", tmp_path / "ws", meta_dir=tmp_path / "meta")
    assert res.ok and res.final_message == "resumed"
    assert [a["resumed"] for a in res.attempts] == [False, True]
    assert res.backoff_s >= 0.05 and res.usage["tokens"] == 20
    assert (tmp_path / "meta" / "command_1.json").exists()


def test_batch_resume_reruns_only_unfinished(tmp_path):
    from rua_rsi.batch import needs_rerun

    def write(name, result):
        d = tmp_path / name / "run_x"
        d.mkdir(parents=True)
        if result is not None:
            (d / "result.json").write_text(json.dumps(result))
        return tmp_path / name

    done = write("a", {"status": "finished", "agent_result": {"ok": True}})
    killed = write("b", None)
    limited = write("c", {"status": "no_policy", "agent_result": {"ok": False, "error": "429 Too Many Requests"}})
    agent_fail = write("d", {"status": "no_policy", "agent_result": {"ok": False, "error": "timeout after 1200s"}})
    flagged = write("e", {"status": "no_policy", "service_error": "503", "agent_result": {"ok": False}})
    assert [needs_rerun(d) for d in (done, killed, limited, agent_fail, flagged)] == [False, True, True, False, True]


def test_codex_reconnect_warning_is_not_an_error(tmp_path):
    from rua_rsi.backends.codex_cli import CodexBackend

    ev = lambda **k: json.dumps(k) + "\n"  # noqa: E731
    ok_run = [ev(type="thread.started", thread_id="t"), ev(type="error", message="Reconnecting... 2/5 (503 Service Unavailable)"),
              ev(type="item.completed", item={"type": "agent_message", "text": "done"}), ev(type="turn.completed", usage={"output_tokens": 5})]
    p = CodexBackend.__new__(CodexBackend).parse_events(ok_run, tmp_path / "a.txt")
    assert not p.get("is_error") and "Reconnecting" in p["warning"] and p["usage"]["output_tokens"] == 5
    failed = [ev(type="thread.started", thread_id="t"), ev(type="error", message="exceeded retry limit, last status: 429"),
              ev(type="turn.failed", error={"message": "exceeded retry limit, last status: 429 Too Many Requests"})]
    q = CodexBackend.__new__(CodexBackend).parse_events(failed, tmp_path / "b.txt")
    assert q["is_error"] and "429" in q["error"]


def test_sandbox_env_scrub():
    from rua_rsi.sandbox import leaky_env_keys

    env = {"LIBERO_CONFIG_PATH": "/x", "PWD": "/data/runs/batch_round2/job", "HOME": "/home/u", "OLDPWD": "/a",
           "PATH": "/usr/bin", "MUJOCO_EGL_DEVICE_ID": "3", "X": "/opt/LIBERO-PRO"}
    assert leaky_env_keys(env) == ["LIBERO_CONFIG_PATH", "OLDPWD", "PWD", "X"]


def test_libero_plus_and_frozen_library():
    from rua_rsi.batch import scenario_name
    from rua_rsi.harness.workspace import render_prompt
    from rua_rsi.loop import TaskSpec, server_env

    assert scenario_name({"benchmark": "libero_plus", "suite": "libero_object", "task": 1397, "init": 0}) == "plus_object_t1397"
    env = server_env(TaskSpec("libero_object", 0, 0, 0, benchmark="libero_plus"))
    assert env["RUA_RSI_BENCHMARK"] == "libero_plus" and "LIBERO-plus" in env["PYTHONPATH"]
    assert server_env(TaskSpec("libero_object", 0, 0, 0))["RUA_RSI_BENCHMARK"] == "libero"


def test_library_check_follows_imports(tmp_path):
    from rua_rsi.harness.run_policy import library_problems

    ws = tmp_path
    (ws / "library" / "skills").mkdir(parents=True)
    (ws / "library" / "world_routines").mkdir()
    (ws / "library" / "__init__.py").write_text("")
    (ws / "library" / "skills" / "__init__.py").write_text("")
    (ws / "library" / "skills" / "grasp.py").write_text("from .util import f\n\ndef g():\n    return f()\n")
    (ws / "library" / "skills" / "util.py").write_text("def f():\n    return 1\n")
    (ws / "library" / "world_routines" / "build.py").write_text("import mujoco\nnp = __import__('numpy')\n")
    (ws / "policy.py").write_text("from library.skills.grasp import g\n\ndef run(robot):\n    g()\n")
    assert library_problems(ws / "policy.py") == []          # world routines are not imported by the policy
    (ws / "library" / "skills" / "util.py").write_text("x = __import__('os')\n\ndef f():\n    return 1\n")
    assert any("util.py" in p and "__import__" in p for p in library_problems(ws / "policy.py"))
    (ws / "policy.py").write_text("import library.world_routines.build\n\ndef run(robot):\n    pass\n")
    assert any("build.py" in p and "mujoco" in p for p in library_problems(ws / "policy.py"))


_MINI_WORLD = """<mujoco><option timestep="0.002"/>
  <worldbody>
    <body name="table" pos="0 0 0.875"><geom type="box" size="0.4 0.4 0.025"/></body>
    <camera name="agentview" pos="1 0 1.5" xyaxes="0 1 0 -0.6 0 0.8"/>
    <body name="ee_target" mocap="true" pos="0 0 1.0"/>
    <body name="gripper" pos="0 0 1.0" gravcomp="1"><freejoint/>
      <site name="ee_site" pos="0 0 0" size="0.004"/>
      <geom name="palm" type="box" pos="0 0 0.068" size="0.012 0.052 0.012" mass="0.3"/>
      <body name="finger_left_body" pos="0 0 0.026" gravcomp="1">
        <joint name="finger_left" type="slide" axis="0 1 0" range="0 0.04" damping="8"/>
        <geom name="finger_left_pad" type="box" pos="0 0.005 0" size="0.009 0.005 0.028" mass="0.05"/></body>
      <body name="finger_right_body" pos="0 0 0.026" gravcomp="1">
        <joint name="finger_right" type="slide" axis="0 -1 0" range="0 0.04" damping="8"/>
        <geom name="finger_right_pad" type="box" pos="0 -0.005 0" size="0.009 0.005 0.028" mass="0.05"/></body>
    </body>
    <body name="cube" pos="0.2 0 0.92"><freejoint/><geom type="box" size="0.02 0.02 0.02" mass="0.4"/></body>
  </worldbody>
  <equality><weld body1="ee_target" body2="gripper"/></equality>
  <actuator><position name="finger_left" joint="finger_left" kp="300" ctrlrange="0 0.04" forcerange="-40 40"/>
    <position name="finger_right" joint="finger_right" kp="300" ctrlrange="0 0.04" forcerange="-40 40"/></actuator>
</mujoco>"""


def test_panda_gripper_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mujoco")
    import numpy as np

    from rua_rsi.world.sim_robot import SimRobot

    xml = tmp_path / "world.xml"
    xml.write_text(_MINI_WORLD)

    def closing_steps(profile: str) -> tuple[int, SimRobot]:
        monkeypatch.setenv("RUA_RSI_SIM_GRIPPER", profile)
        monkeypatch.setenv("RUA_RSI_SIM_MASS", "real")
        s = SimRobot(xml, render=False)
        s._grip_closed = True
        for k in range(1, 30):
            s._control_step()
            if s.state()["gripper_opening_m"] < 0.01:
                return k, s
        return 99, s

    k_template, _ = closing_steps("template")
    k_panda, s = closing_steps("panda")
    assert k_template <= 3 and 7 <= k_panda <= 12          # the real gripper needs ~9 steps to close
    pad = s.model.geom("finger_left_pad")
    lo = s.data.geom_xpos[pad.id][2] - pad.size[2] - s.data.site("ee_site").xpos[2]
    assert abs(lo + 0.0095) < 1e-3                          # pads reach 9.5 mm below eef_pos
    palm = s.model.geom("palm")
    assert abs(s.data.geom_xpos[palm.id][2] - palm.size[2] - s.data.site("ee_site").xpos[2] - 0.030) < 1e-3
    assert s.profile["masses_capped"] == {"cube": 0.4}
    assert float(np.sum(s.model.body_mass[s.model.body("cube").id])) <= 0.0801


def test_practice_gate_reports_missing_files(tmp_path: Path) -> None:
    from rua_rsi.metrics import practice_gate

    (tmp_path / "world.xml").write_text(_MINI_WORLD)
    msg = practice_gate(tmp_path, [], 100)
    assert msg and "policy.py, success.py are missing" in msg


def test_world_tools_prompt_block() -> None:
    from rua_rsi.harness.workspace import render_prompt

    assert "rua_rsi.world.objects auto" in render_prompt("rsi_evolve", "x", 10, 5)
    assert "rua_rsi.world.objects" not in render_prompt("direct", "x", 10, 5)
    with pytest.raises(ValueError):
        render_prompt("world_reset", "x", 10, 5)

def test_harness_is_the_paper_harness(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from rua_rsi import settings
    from rua_rsi.harness.workspace import render_prompt, write_py_wrapper

    for k in list(settings.SIM_PROFILE) + ["RUA_RSI_HARNESS", "RUA_RSI_SIM_TIMING"]:
        monkeypatch.delenv(k, raising=False)
    assert settings.harness_version() == "v1.6" and settings.sim_timing() == "real"
    assert settings.sim_profile() == {"RUA_RSI_SIM_GRIPPER": "panda", "RUA_RSI_SIM_MASS": "real", "RUA_RSI_SIM_ARM": "compliant"}
    text = render_prompt("rsi_evolve", "x", 10, 5)
    assert "contract.md" in text and "rua_rsi.world.objects" in text
    assert "contract.md" not in render_prompt("direct", "x", 10, 5)
    py = write_py_wrapper(tmp_path).read_text()
    assert "RUA_RSI_SIM_TIMING=real" in py and "RUA_RSI_HARNESS=v1.6" in py and "export RUA_RSI_SIM_ARM=compliant" in py
    monkeypatch.setenv("RUA_RSI_SIM_ARM", "rigid")  # explicit values win
    assert settings.sim_profile()["RUA_RSI_SIM_ARM"] == "rigid"
    monkeypatch.setenv("RUA_RSI_HARNESS", "v1.4")
    with pytest.raises(ValueError):
        settings.harness_version()

def test_reach_warnings(tmp_path: Path) -> None:
    from rua_rsi.world.practice import reach_warnings

    # reach: base = start - (0.452, 0, 0.262); a goal 0.70 m out at table height is flagged, one 0.45 m out is not
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "state_t0.json").write_text('{"eef_pos": [-0.21, 0.0, 1.17]}')

    class FakeSim:
        move_targets = [[-0.21 - 0.452 + 0.45, 0.0, 0.93], [-0.21 - 0.452 + 0.70, 0.0, 0.93]]

    rw = reach_warnings(FakeSim(), frames)
    assert rw["available"] and len(rw["far_goals"]) == 1 and abs(rw["far_goals"][0]["from_base_horizontal_m"] - 0.70) < 1e-3

def test_bounded_moves() -> None:
    from rua_rsi.world.practice import bounded_moves

    class FakeSim:
        move_calls = [{"goal": [0, 0, 1], "max_steps": 120, "distance_m": 0.05},   # needs ~14: flagged, suggest 15
                      {"goal": [0, 0, 1], "max_steps": 30, "distance_m": 0.10}]    # needs ~2 x 10.4 = 21: fine

    bm = bounded_moves(FakeSim())
    assert bm["n_move_to"] == 2 and len(bm["loose"]) == 1 and bm["loose"][0]["suggested_max_steps"] == 15

def test_robocasa_prompt_and_task_ids() -> None:
    from rua_rsi.cli import task_id
    from rua_rsi.harness.workspace import render_prompt

    assert task_id("12") == 12 and task_id("OpenDrawer") == "OpenDrawer"
    text = render_prompt("direct", "open the drawer", 500, 20, "robocasa")
    assert "in a kitchen" in text and "move_base" in text and "at a table" not in text.splitlines()[0]
    assert "move_base" not in render_prompt("direct", "x", 10, 5)


def test_client_arm_keyword() -> None:
    from rua_rsi.reality.client import RobotClient

    class Conn:
        def __init__(self):
            self.calls = []

        def call(self, method, *args, **kw):
            self.calls.append((method, args, kw))
            return {}

    c = RobotClient.__new__(RobotClient)
    c._conn = Conn()
    c.move_to([0, 0, 1])
    c.close_gripper()
    c.move_delta([0, 0, 0.1])
    assert all("arm" not in kw for _, _, kw in c._conn.calls)  # one-arm servers never see it
    c.move_to([0, 0, 1], arm="left")
    c.open_gripper(arm="right")
    assert c._conn.calls[-2][2]["arm"] == "left" and c._conn.calls[-1][2]["arm"] == "right"

def test_policy_robot_api_check(tmp_path) -> None:
    from rua_rsi import metrics

    p = tmp_path / "policy.py"
    p.write_text("def run(bot2):\n    bot2.move_to([0, 0, 1])\n    if bot2.steps_remaining() > 5:\n        bot2.wait(2)\n"
                 "    helper = object()\n    helper.anything = 1\n")
    assert metrics.unknown_robot_calls(p) == ["steps_remaining"]
    p.write_text("def run(robot):\n    s = robot.state()['steps_left']\n    robot.close_gripper()\n")
    assert metrics.unknown_robot_calls(p) == []

def _twin_frames(d: Path) -> Path:
    """Synthetic two-arm first frames: a head camera over a flat table at z = 0.74 and two grippers' start states."""
    f = d / "frames"
    f.mkdir(parents=True)
    rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.8, -0.6], [0.0, 0.6, 0.8]])
    pos = np.array([0.0, -0.45, 1.35])
    w, h = 160, 120
    cal = make_calib(w, h, 37.0, pos, rot)
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    ray = np.stack([(u - cal["cx"]) / cal["fx"], -(v - cal["cy"]) / cal["fy"], -np.ones_like(u)], -1) @ rot.T
    depth = ((0.74 - pos[2]) / ray[..., 2]).astype(np.float32)
    (f / "agentview_t0_calib.json").write_text(json.dumps(cal))
    np.save(f / "agentview_t0_depth.npy", depth)
    q = [0.7071, 0.0, 0.0, 0.7071]  # gripper pointing forward (+y), as the real arms start
    st = {"steps_used": 0, "steps_left": 400,
          "left": {"eef_pos": [-0.30, -0.19, 0.94], "eef_quat_wxyz": q, "yaw": 0.0, "gripper_command": "open"},
          "right": {"eef_pos": [0.30, -0.19, 0.94], "eef_quat_wxyz": q, "yaw": 0.0, "gripper_command": "open"}}
    st["eef_pos"] = st["right"]["eef_pos"]
    (f / "state_t0.json").write_text(json.dumps(st))
    return f


def test_twin_world_api_and_reach(tmp_path: Path) -> None:
    """Two-arm practice world: starter world, the two-arm API, reach and timing."""
    import inspect

    from rua_rsi.world.init import build_world_xml
    from rua_rsi.world.twin_robot import TwinSimRobot, is_twin_world

    frames = _twin_frames(tmp_path)
    xml, meta = build_world_xml(frames)
    assert meta["arms"] == 2 and 'name="gripper_left"' in xml and 'name="ee_site_left"' in xml
    (tmp_path / "world.xml").write_text(xml)
    assert is_twin_world(tmp_path / "world.xml")
    sim = TwinSimRobot(tmp_path / "world.xml", img_hw=120, img_w=160, max_steps=400, render=False)
    for name in ("move_to", "move_delta", "open_gripper", "close_gripper"):   # one arm at a time, or both
        assert "arm" in inspect.signature(getattr(TwinSimRobot, name)).parameters, name
    st = sim.state()
    assert set(st) == {"steps_used", "steps_left", "left", "right", "eef_pos", "gripper_command", "gripper_opening_m"}
    assert set(st["left"]) == {"eef_pos", "eef_quat_wxyz", "yaw", "gripper_command", "gripper_opening", "gripper_target", "gripper_drive"}
    assert np.allclose(st["right"]["eef_quat_wxyz"], [0.7071, 0, 0, 0.7071], atol=1e-3)  # starts as the real gripper
    r = sim.move_to([0.20, -0.09, 0.79], arm="right")  # first move: 13 + 85 x 0.206 + 25 steps
    assert r["planned"] and r["reached"] and 50 <= r["steps_used"] <= 60
    n0 = sim.steps
    far = sim.move_to([0.30, 0.10, 0.80], arm="right")  # 29 cm forward of the start: out of reach, one step
    assert not far["planned"] and not far["reached"] and sim.steps == n0 + 1
    b = sim.move_both([-0.20, -0.14, 0.80], [0.20, -0.09, 0.84])
    assert b["left"]["planned"] and b["right"]["reached"]
    sim.close_gripper(arm="both")
    assert sim.state()["left"]["gripper_command"] == "closed"
    with pytest.raises(RuntimeError):
        sim.step_raw([0.0] * 14)


def test_practice_policy_sees_only_the_robot_api(tmp_path: Path) -> None:
    """A policy in the practice world gets the real API only: it cannot read or widen the world robot's reach box."""
    import subprocess
    import sys

    from rua_rsi.world.init import build_world_xml

    frames = _twin_frames(tmp_path)
    (tmp_path / "world.xml").write_text(build_world_xml(frames)[0])
    (tmp_path / "policy.py").write_text(
        "def run(robot):\n"
        "    assert type(robot).__name__ == 'RobotClient'\n"
        "    assert not hasattr(robot, '_start') and not hasattr(robot, 'reachable') and not hasattr(robot, 'mj')\n"
        "    r = robot.move_to([-0.30, 0.10, 0.80], arm='left')\n"
        "    assert not r['planned']\n")
    out = subprocess.run([sys.executable, "-m", "rua_rsi.world.practice", "--world", str(tmp_path / "world.xml"), "--frames",
                          str(frames), "--policy", str(tmp_path / "policy.py"), "--no-render", "--max-steps", "50"],
                         capture_output=True, text=True, cwd=tmp_path,
                         env={**os.environ, "RUA_RSI_TOOLLOG": "0", "PYTHONPATH": str(Path(__file__).resolve().parents[1])})
    rep = json.loads(out.stdout)
    assert rep["status"] == "finished", rep


def test_live_and_meta_prompts() -> None:
    """Live modes (10-20): every prompt renders with no placeholder left, and names the real-step tool."""
    import re

    from rua_rsi.harness.workspace import render_prompt

    for mode in ("online", "rsi_evolve", "rsi_real", "meta_real"):
        for bench in ("libero_max", "robocasa"):
            t = render_prompt(mode, "put the bowl on the plate", 300, 20, bench, real_minutes=16)
            assert not re.findall(r"\{[a-z_]+\}", t), (mode, bench)
            assert "## Identify the target first" in t
            if mode != "rsi_evolve":
                assert "rua_rsi.harness.real_step" in t


def test_real_step_static_check() -> None:
    from rua_rsi.harness.real_step import source_problems

    assert source_problems("import mujoco\nrobot.observe()")
    assert not source_problems("import numpy as np\nprint(robot.state())")


def test_sandbox_extra_ro_bind(tmp_path: Path) -> None:
    import dataclasses

    from rua_rsi.sandbox import SandboxSpec

    sb = SandboxSpec.default()
    if not sb.available():
        pytest.skip("bwrap not installed")
    p = dataclasses.replace(sb, extra_ro=[("/tmp/x.sock", "/tmp/reality.sock")]).prefix(tmp_path)
    i = p.index("/tmp/x.sock")
    assert p[i - 1] == "--ro-bind" and p[i + 1] == "/tmp/reality.sock" and p.index("--tmpfs") < i


def test_meta_store_and_validation(tmp_path: Path) -> None:
    """Meta-harness store: best version by success rate (ties to the later one); candidates with a forbidden import or
    a robot call the robot does not have are rejected."""
    import sys

    from rua_rsi.meta import store as st
    from rua_rsi.meta.evolve import validate

    for k, (ok, n) in enumerate([(3, 6), (5, 6), (5, 6)]):
        v = tmp_path / "store" / f"v{k}"
        v.mkdir(parents=True)
        (v / "score.json").write_text(json.dumps({"n": n, "success": ok, "rate": ok / n, "episodes": []}))
    assert st.best(tmp_path / "store").name == "v2"
    c = tmp_path / "cand"
    (c / "library" / "skills").mkdir(parents=True)
    (c / "library" / "__init__.py").touch()
    (c / "library" / "skills" / "__init__.py").touch()
    (c / "harness.md").write_text("# Harness\n\n1. Look, then grasp, then check the gripper opening.\n")
    (c / "library" / "skills" / "grasp.py").write_text("import numpy as np\n\ndef grasp(robot, xyz):\n    return robot.move_to(xyz, max_steps=30)\n")
    assert validate(c, sys.executable) == []
    (c / "library" / "skills" / "bad.py").write_text("import mujoco\n\ndef f(robot):\n    return robot.teleport([0, 0, 0])\n")
    probs = validate(c, sys.executable)
    assert any("forbidden import" in p for p in probs) and any("teleport" in p for p in probs)
