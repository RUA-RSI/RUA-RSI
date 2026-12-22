"""The Franka station, live: check the connection, run one RUA-RSI trial (stage 2), or run a program once.

    # no motion: connect, read the state, save both camera images
    python -m rua_rsi.franka.run_real check --io station:rua_rsi.franka.station_io:RsiStationIO --out trials/check
    # RUA-RSI stage 2: a live agent (Codex by default, GPT-6 Astra) with the hand-over of one task
    python -m rua_rsi.franka.run_real trial --handover tasks/cube_bowl --io station:rua_rsi.franka.station_io:RsiStationIO
    # Online baseline: a live agent with no hand-over (only the task, the first frames and the API)
    python -m rua_rsi.franka.run_real trial --online --handover tasks/cube_bowl --io station:... --minutes 45
    # Direct baseline: one program written from the first frames, run once (rua_rsi.franka.direct_real)
    python -m rua_rsi.franka.direct_real trial --handover tasks/cube_bowl --io station:...
    # no LLM: run the hand-over's dry run (test_plan.py) or another program's run(robot) once
    python -m rua_rsi.franka.run_real scripted --handover tasks/cube_bowl --io station:...
    # a dry run of the whole path without the robot: the agent-built world of the hand-over stands in for the station
    python -m rua_rsi.franka.run_real trial --handover tasks/cube_bowl --io sim:tasks/cube_bowl:1

Everything is logged in the trial folder: the agent's reasoning (``agent_events.jsonl``), every script it ran
(``workspace/real/steps/``), the frames after each (``workspace/real/``), every command (``commands.jsonl``).
The operator scores the trial: ``python -m rua_rsi.franka.run_real score --trial <dir> --success yes --notes "..."``.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HANDOVER_FILES = ("harness.md", "contract.md", "goal.json", "notes.md", "scene.xml", "success.py", "test_plan.py", "task.json",
                  "cameras.json")


def start_server(env: dict, run_dir: Path) -> tuple[subprocess.Popen, str, Path]:
    keys = run_dir / "keys"; keys.mkdir(parents=True, exist_ok=True); os.chmod(keys, 0o700)
    (keys / "agent.key").write_bytes(secrets.token_bytes(32)); (keys / "admin.key").write_bytes(secrets.token_bytes(32))
    sock = os.path.join(tempfile.gettempdir(), f"wrsi_franka_{secrets.token_hex(4)}.sock")
    cmd = [sys.executable, "-m", "rua_rsi.reality.server", "--benchmark", "franka_station", "--suite", "station", "--socket", sock,
           "--agent-key-file", str(keys / "agent.key"), "--admin-key-file", str(keys / "admin.key")]
    log = open(run_dir / "server.log", "w")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 300:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                raise RuntimeError(f"station server exited; see {run_dir / 'server.log'}")
            continue
        if line.startswith('{"ready"'):
            import threading

            def _drain(f=proc.stdout, out=log):
                for x in f:
                    try:
                        out.write(x); out.flush()
                    except Exception:  # noqa: BLE001
                        pass
            threading.Thread(target=_drain, daemon=True).start()
            return proc, sock, keys
    proc.kill()
    raise RuntimeError("station server did not start")


def _prepare(a: argparse.Namespace, online: bool) -> tuple[Path, Path, Path, dict[str, Any], dict[str, str]]:
    from ..harness.workspace import prompt_text, write_py_wrapper
    from . import station

    ho = Path(a.handover).resolve()
    name = json.loads((ho / "task.json").read_text())["task"]
    kind = "online" if online else ("scripted" if a.cmd == "scripted" else "trial")
    run_dir = Path(a.out or f"trials/franka_{kind}_{name}_{time.strftime('%m%d_%H%M%S')}").resolve()
    ws = run_dir / "workspace"
    run_dir.mkdir(parents=True, exist_ok=True); ws.mkdir(exist_ok=True)
    task = json.loads((ho / "task.json").read_text())
    if getattr(a, "instruction", None):
        task["instruction"], task["instruction_source"] = a.instruction, "given on the command line"
    for f in () if online else HANDOVER_FILES:
        if (ho / f).exists():
            shutil.copy(ho / f, ws / f)
    (run_dir / "task.json").write_text(json.dumps(task, indent=1)); (ws / "task.json").write_text(json.dumps(task, indent=1))
    if not online and (ho / "library").exists():
        shutil.copytree(ho / "library", ws / "library", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ho / "frames", ws / "frames", dirs_exist_ok=True)
    (ws / "robot_api.md").write_text(prompt_text(station.prompt_name("robot_api_franka.md")))
    write_py_wrapper(ws)
    env = dict(os.environ, RUA_RSI_FRANKA_IO=a.io, RUA_RSI_FRANKA_TASK=str(run_dir / "task.json"),
               RUA_RSI_FRANKA_LOG=str(run_dir / "commands.jsonl"), RUA_RSI_BENCHMARK="franka_station")
    return ho, run_dir, ws, task, env


def trial(a: argparse.Namespace) -> None:
    from ..backends import get_backend
    from ..harness.workspace import prompt_text
    from . import station
    from ..reality.client import RobotClient
    from ..reality.libero_env import save_observation
    from ..sandbox import SandboxSpec
    from ..se3.run_real import sandbox_works

    online = bool(a.online)
    ho, run_dir, ws, task, env = _prepare(a, online)
    meta = run_dir / "agent"
    proc, sock, keys = start_server(env, run_dir)
    admin = RobotClient(sock, (keys / "admin.key").read_bytes(), role="admin")
    t0 = time.time()
    try:
        save_observation(admin.observe(), ws / "real", "start")
        text = prompt_text(a.prompt or station.prompt_name("online_franka.md" if online else "rsi_real_franka.md"))
        for k, v in {"instruction": task["instruction"], "max_steps": task["max_steps"], "minutes": max(5, int(a.minutes * 0.8))}.items():
            text = text.replace("{" + k + "}", str(v))
        (run_dir / "prompt.md").write_text(text)
        kw: dict[str, Any] = {"auth": a.auth, "model": a.model, "timeout_s": a.minutes * 60, "effort": None}
        if a.backend == "local":
            kw["endpoint"] = a.endpoint
        works = sandbox_works()
        if a.sandbox == "on" and not works:
            raise SystemExit("--sandbox on: bubblewrap is missing or cannot run here (apt install bubblewrap), or use --sandbox off")
        use_sb = a.sandbox == "on" or (a.sandbox == "auto" and works)
        if a.sandbox == "auto" and not works:
            print("[franka] bubblewrap is not usable here: the agent runs without the outer sandbox, in its workspace", file=sys.stderr)
        if a.backend == "codex":
            # inside our sandbox Codex's own is redundant; on a Linux kernel where bubblewrap cannot create namespaces,
            # Codex's own sandbox (also bubblewrap) cannot either, and every command it runs would fail
            own_fails = sys.platform.startswith("linux") and shutil.which("bwrap") is not None and not works
            if own_fails and not use_sb and not os.environ.get("RUA_RSI_CODEX_SANDBOX"):
                print("[franka] this kernel does not let bubblewrap create namespaces: Codex runs without its own sandbox, "
                      "in the trial workspace", file=sys.stderr)
            kw["sandbox"] = os.environ.get("RUA_RSI_CODEX_SANDBOX") or ("danger-full-access" if (use_sb or own_fails) else "workspace-write")
        b = get_backend(a.backend, **kw)
        if a.backend == "codex":
            b.extra_args = list(getattr(b, "extra_args", []) or []) + ["-c", "sandbox_workspace_write.network_access=true"]
        if use_sb:
            import dataclasses
            sb = dataclasses.replace(SandboxSpec.default(), extra_ro=[(sock, "/tmp/reality.sock"), (str(keys / "agent.key"), "/tmp/agent.key")])
        else:
            sb = None
            (ws / ".reality.json").write_text(json.dumps({"socket": sock, "key_file": str(keys / "agent.key")}))
        b.build_env(sandboxed=use_sb)
        images = [ws / "real" / f"{c}_start.png" for c in ("side", "wrist")] if a.backend in ("codex", "local") else []
        res = b.run(text, ws, images=images, log_path=run_dir / "agent_events.jsonl", meta_dir=meta, sandbox=sb)
        st = admin.state()
        steps = [json.loads(l) for l in (ws / "real" / "log.jsonl").read_text().splitlines()] if (ws / "real" / "log.jsonl").exists() else []
        out = {"task": task["task"], "mode": "online (live agent, no hand-over)" if online else "RUA-RSI trial (live agent with the hand-over)",
               "handover": None if online else str(ho), "io": a.io, "backend": a.backend, "model": b.model, "minutes_limit": a.minutes,
               "steps_used": st["steps_used"], "budget": task["max_steps"], "scripts": len(steps),
               "script_status": {s: sum(1 for x in steps if x.get("status") == s) for s in {x.get("status") for x in steps}},
               "wall_s": round(time.time() - t0, 1), "agent_result": res.to_json(), "sandbox": use_sb,
               "success_in_stand_in": admin._admin("success_info") if a.io.startswith("sim:") else None,
               "video": admin._admin("save_video", str(run_dir / "cameras.mp4"))}
        try:
            save_observation(admin.observe(), ws / "real", "end")
        except Exception:  # noqa: BLE001
            pass
        (run_dir / "trial.json").write_text(json.dumps(out, indent=1, default=str))
        print(json.dumps({k: out[k] for k in ("task", "steps_used", "scripts", "script_status", "wall_s", "success_in_stand_in")}, default=str))
    finally:
        try:
            admin._admin("shutdown"); admin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


def scripted(a: argparse.Namespace) -> None:
    """No LLM: run the hand-over's test_plan.py (its dry run; a smoke test of the adapter, the station and the skills) or
    ``--policy``'s ``run(robot)`` once, in-process through the adapter."""
    import importlib.util
    import traceback

    from ..reality.libero_env import save_observation
    from .station_reality import FrankaStationReality

    # a Direct trial (direct_real.trial, bare=True) runs its own program in a workspace without the hand-over's files
    ho, run_dir, ws, task, env = _prepare(a, bool(getattr(a, "bare", False)))
    os.environ.update({k: v for k, v in env.items() if k.startswith("RUA_RSI_")})
    st = FrankaStationReality()
    robot = st.robot
    prog = Path(a.policy).resolve() if a.policy else ws / "test_plan.py"
    save_observation(robot.observe(), ws / "real", "start")
    cwd = os.getcwd(); os.chdir(ws); sys.path.insert(0, str(ws))
    t0, status, err = time.time(), "finished", None
    try:
        spec = importlib.util.spec_from_file_location("scripted_program", prog)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
        mod.run(robot)
    except BaseException as exc:  # noqa: BLE001
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
        err = traceback.format_exc(limit=4)
    finally:
        os.chdir(cwd)
    save_observation(robot.observe(), ws / "real", "end")
    out = {"task": task["task"], "program": str(prog), "io": a.io, "status": status, "error": err, "steps_used": robot.steps,
           "wall_s": round(time.time() - t0, 1), "success_in_stand_in": st.success_info() if st.sim is not None else None,
           "video": st.save_video(str(run_dir / "cameras.mp4"))}
    (run_dir / "scripted.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    st.close()


def pose_convention(cfg: dict[str, Any], r: dict[str, Any]) -> dict[str, Any]:
    """Does the station's reported ``ee_pose`` mean what RUA-RSI assumes (the flange, fr3_link8, in the base frame, with
    extrinsic xyz Euler angles)? Compares it with the FR3 model's forward kinematics of the reported joints."""
    import math

    import mujoco
    import numpy as np

    from . import station

    try:
        m = station.build_spec(cfg, None, None, lights=False).compile()
        d = mujoco.MjData(m)
        d.qpos[[m.joint(f"fr3_joint{i}").qposadr[0] for i in range(1, 8)]] = r["q"]
        mujoco.mj_kinematics(m, d)
        p_fk = np.array(d.site("flange").xpos); R_fk = np.array(d.site("flange").xmat).reshape(3, 3)
        p = np.asarray(r["ee_pose"][:3], dtype=float); R = station.euler_xyz_to_R(r["ee_pose"][3:6])
        dp = float(np.linalg.norm(p - p_fk))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R_fk.T @ R) - 1) / 2))))
        out = {"ee_pose_vs_fk_m": round(dp, 4), "ee_rot_vs_fk_deg": round(ang, 2), "fk_flange_pose": [round(float(x), 4) for x in p_fk]
               + [round(x, 4) for x in station.R_to_euler_xyz(R_fk)], "ok": dp < 0.01 and ang < 3.0}
        if not out["ok"]:
            tcp = p_fk + R_fk @ np.array([0, 0, float(cfg["tcp_offset_m"])])
            hints = []
            if np.linalg.norm(p - tcp) < 0.02 or abs(float(np.linalg.norm(p - p_fk)) - 0.1034) < 0.02:
                hints.append("ee_pose looks like a tool point, not the flange: report the flange (fr3_link8) pose, or tell us the offset")
            if dp < 0.01:
                hints.append("the position matches but the rotation does not: check the Euler convention (extrinsic xyz, radians)")
            out["hint"] = hints or ["ee_pose does not match the FR3 kinematics of the reported joints: check units, frame and joint order"]
        return out
    except Exception as exc:  # noqa: BLE001
        return {"ok": None, "error": f"{type(exc).__name__}: {exc}"}


def check(a: argparse.Namespace) -> None:
    """Connect, read the state and save both cameras' images. Moves nothing."""
    from PIL import Image

    from . import station
    from .robot import FrankaRobot
    from .station_reality import make_station_io

    out = Path(a.out or f"trials/franka_check_{time.strftime('%m%d_%H%M%S')}"); out.mkdir(parents=True, exist_ok=True)
    cfg = station.load_config()
    rep: dict[str, Any] = {"io": a.io, "station_config": os.environ.get("RUA_RSI_FRANKA_STATION") or "packaged estimate"}
    io = make_station_io(a.io)
    try:
        r = io.read()
        rep["read"] = r
        rep["pose_convention"] = pose_convention(cfg, r)
        robot = FrankaRobot(io, cfg, 1, real=True)
        rep["state"] = robot.state()
        imgs = io.images()
        for c in station.CAMERAS:
            im = imgs[c]
            Image.fromarray(im).save(out / f"{c}_native.png")
            n = cfg["cameras"][c]["native"]
            rep[f"{c}_image"] = {"shape": list(im.shape), "dtype": str(im.dtype), "config_expects": [n["height"], n["width"], 3],
                                 "matches_config": list(im.shape[:2]) == [n["height"], n["width"]]}
        obs = robot.observe()
        for c in station.CAMERAS:
            Image.fromarray(obs["cameras"][c]["rgb"]).save(out / f"{c}.png")
            (out / f"{c}_calib.json").write_text(json.dumps(obs["cameras"][c]["calib"], indent=1))
        rep["ok"] = True
    except Exception as exc:  # noqa: BLE001
        import traceback
        rep["ok"] = False; rep["error"] = traceback.format_exc(limit=6)
    finally:
        c = getattr(io, "close", None)
        if c:
            c()
    (out / "check.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))


def score(a: argparse.Namespace) -> None:
    """The operator's verdict (and notes) for a trial, kept in its trial.json (or scripted.json)."""
    d = Path(a.trial)
    p = d / "trial.json" if (d / "trial.json").exists() else d / "scripted.json"
    t = json.loads(p.read_text())
    t["success"] = a.success.lower() in ("yes", "y", "true", "1"); t["operator_notes"] = a.notes
    t["scored_at"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    p.write_text(json.dumps(t, indent=1)); print(json.dumps({"task": t.get("task"), "success": t["success"], "notes": a.notes}))


PACK_SKIP_DIRS = {"codex_home", "claude_home", "keys", "__pycache__", ".git"}   # agent homes hold (links to) logins
PACK_SKIP_FILES = {"auth.json", ".credentials.json", ".reality.json", "link.key"}
PACK_TEXT = {".md", ".txt", ".json", ".jsonl", ".csv", ".py", ".log", ".yaml", ".toml"}


def pack(a: argparse.Namespace) -> None:
    """Zip trial folders for upload. Leaves out the agent's login (its per-run home links to it), the socket keys and
    every symbolic link, and holds back any text file that looks like it contains a credential."""
    import re
    import zipfile

    from ..se3.evolve_real import FEEDBACK_SECRET

    out_dir = Path(a.out); out_dir.mkdir(parents=True, exist_ok=True)
    trials = [Path(t) for t in a.trials] or sorted(p for p in Path("trials").glob("*") if p.is_dir())
    done = {json.loads(p.read_text()).get("trial") for p in out_dir.glob("*.pack.json")} if not a.trials else set()
    for trial in trials:
        trial = trial.resolve()
        if str(trial) in done or not trial.is_dir():
            continue
        info: dict[str, Any] = {}
        for f in ("trial.json", "scripted.json", "check.json"):
            if (trial / f).exists():
                info = json.loads((trial / f).read_text()); break
        verdict = {True: "success", False: "fail"}.get(info.get("success")) if isinstance(info.get("success"), bool) else "unscored"
        stamp = time.strftime("%Y%m%d_%H%M", time.localtime(trial.stat().st_mtime))
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{trial.name}_{verdict}")
        if trial.name.startswith("check_"):
            name = f"{trial.name}"
        zpath = out_dir / f"{name}.zip"
        kept, held = 0, []
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for root, dirs, files in os.walk(trial, followlinks=False):
                r = Path(root)
                dirs[:] = sorted(d for d in dirs if d not in PACK_SKIP_DIRS and not (r / d).is_symlink())
                for f in sorted(files):
                    p = r / f
                    rel = p.relative_to(trial.parent)
                    if p.is_symlink() or f in PACK_SKIP_FILES or f.endswith((".key", ".pem")):
                        continue
                    if p.suffix.lower() in PACK_TEXT and p.stat().st_size < 50_000_000:
                        if FEEDBACK_SECRET.search(p.read_text(errors="replace")):
                            held.append(str(rel)); continue
                    z.write(p, str(rel)); kept += 1
        rep = {"trial": str(trial), "zip": str(zpath), "files": kept, "megabytes": round(zpath.stat().st_size / 1e6, 1),
               "verdict": verdict, "held_back": held, "packed_at": stamp}
        (out_dir / f"{name}.pack.json").write_text(json.dumps(rep, indent=1))
        print(f"{zpath}  ({rep['megabytes']} MB, {kept} files, {verdict})")
        for h in held:
            print(f"  held back (looks like it holds a credential; check it, and upload it by hand only if it does not): {h}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.franka.run_real")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trial", help="one live episode with a live agent (RUA-RSI stage 2, or --online)")
    c = sub.add_parser("scripted", help="run test_plan.py (or --policy) once, no LLM")
    for x in (t, c):
        x.add_argument("--handover", required=True, help="a hand-over task folder (tasks/<task> in real_robot/franka)")
        x.add_argument("--io", required=True, help="station:<module>:<Class> (the robot) or sim:<folder>[:<seed>] (a stand-in)")
        x.add_argument("--out"); x.add_argument("--instruction", default=None)
    t.add_argument("--backend", default="codex", choices=("codex", "claude", "local"))
    t.add_argument("--auth", default="subscription", choices=("subscription", "api_key", "bedrock"))
    t.add_argument("--model", default=None, help="default: gpt-6-astra (codex; openai.gpt-6-astra on Bedrock), claude-opus-5-5 (claude)")
    t.add_argument("--endpoint"); t.add_argument("--minutes", type=float, default=45)
    t.add_argument("--sandbox", choices=("auto", "on", "off"), default="auto", help="bubblewrap around the agent (Linux)")
    t.add_argument("--prompt", default=None); t.add_argument("--online", action="store_true")
    c.add_argument("--policy", default=None)
    k = sub.add_parser("check", help="connect, read the state, save the camera images; moves nothing")
    k.add_argument("--io", required=True); k.add_argument("--out")
    s = sub.add_parser("score", help="the operator's verdict for a trial")
    s.add_argument("--trial", required=True); s.add_argument("--success", required=True); s.add_argument("--notes", default="")
    pk = sub.add_parser("pack", help="zip trial folders for upload, without logins, keys or links")
    pk.add_argument("trials", nargs="*", help="trial folders (default: every folder in trials/ not packed yet)")
    pk.add_argument("--out", default="uploads")
    a = ap.parse_args(argv)
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    {"trial": trial, "scripted": scripted, "check": check, "score": score, "pack": pack}[a.cmd](a)


if __name__ == "__main__":
    main()
