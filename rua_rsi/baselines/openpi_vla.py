"""A LIBERO-trained VLA (openpi's pi0.5-LIBERO by default) as a baseline on RUA-RSI's scenes.

The policy runs in openpi's own policy server (``scripts/serve_policy.py``, websocket); this client plays RUA-RSI's
scene through the same reality server every RUA-RSI method uses (same scene, init state, LIBERO-MAX event, step
budget and success check) and feeds the policy exactly what openpi's LIBERO example (``examples/libero/main.py``)
feeds it:

* images: agentview and wrist, rotated 180 deg from the raw render (openpi's ``[::-1, ::-1]``), padded-resized to 224;
* state: end-effector position, its orientation as an axis-angle, the two finger joint positions (8 values);
* prompt: the task sentence;
* actions: 7-D OSC_POSE deltas + gripper, executed as they come, re-planning every ``--replan`` steps (5, as theirs).

LIBERO's own 10 settle steps happen inside the reality server before the episode (as for every method). Scoring:
LIBERO's protocol within the standard budget.

Run (server first, on a GPU):
  cd openpi && uv run scripts/serve_policy.py --env LIBERO --port 8000
  python -m rua_rsi.baselines.openpi_vla batch --set benchmarks/v1/libero_pro_test160.json --out runs/vla_pi05_pro \
      --gpus 0-3 --per-gpu 4 --server ws://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def _quat_xyzw_to_axisangle(q: Any) -> np.ndarray:
    """robosuite's quat2axisangle (openpi's LIBERO example uses it for the state)."""
    q = np.asarray(q, dtype=np.float64).copy()
    q[3] = min(1.0, max(-1.0, q[3]))
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


def _resize_with_pad(img: np.ndarray, size: int) -> np.ndarray:
    """openpi_client.image_tools.resize_with_pad, for one HxWx3 uint8 image."""
    from PIL import Image

    h, w = img.shape[:2]
    ratio = max(w / size, h / size)
    nw, nh = int(w / ratio), int(h / ratio)
    im = Image.fromarray(img).resize((nw, nh), resample=Image.BILINEAR)
    out = Image.new("RGB", (size, size), 0)
    out.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(out)


def run_episode(sc: dict[str, Any], server: str, run_dir: Path, replan: int = 5, img_hw: int = 256,
                resize: int = 224) -> dict[str, Any]:
    from openpi_client import websocket_client_policy  # pip install openpi-client

    from rua_rsi.baselines.showharness import standard_budget
    from rua_rsi.loop import TaskSpec, _start_server
    from rua_rsi.reality.client import BudgetExceeded, RobotClient

    run_dir.mkdir(parents=True, exist_ok=True)
    if sc.get("max_cases"):  # a LIBERO-MAX scene indexes its set's case file
        os.environ["RUA_RSI_LIBERO_MAX_CASES"] = str(sc["max_cases"])
    std = standard_budget(sc)
    task = TaskSpec(suite=sc["suite"], task_id=int(sc["task"]), init_index=int(sc.get("init", 0)), seed=int(sc.get("seed", 0)),
                    img_hw=img_hw, max_steps=std, n_frames=3, benchmark=sc.get("benchmark", "libero"))
    out: dict[str, Any] = {"scene": sc, "method": "vla_openpi", "server": server, "standard_budget": std}
    t0 = time.time()
    proc, sock, agent_key, admin_key, _ = _start_server(task, run_dir)
    admin, agent = RobotClient(sock, admin_key, role="admin"), RobotClient(sock, agent_key)
    try:
        host, _, port = server.replace("ws://", "").partition(":")
        policy = websocket_client_policy.WebsocketClientPolicy(host, int(port or 8000))
        out["instruction"] = instr = admin._admin("info")["instruction"]
        for _ in range(task.n_frames - 1):  # parity with the other methods
            admin.wait(1)
        n_calls, steps = 0, 0
        try:
            while True:
                obs = agent.observe()
                s = obs["state"]
                # RUA-RSI frames are raw[::-1]; openpi's LIBERO input is raw[::-1, ::-1]
                av = np.ascontiguousarray(obs["cameras"]["agentview"]["rgb"][:, ::-1])
                wr = np.ascontiguousarray(obs["cameras"]["wrist"]["rgb"][:, ::-1])
                w = float(s["gripper_opening_m"]) / 2.0
                state = np.concatenate([np.asarray(s["eef_pos"]), _quat_xyzw_to_axisangle(s["eef_quat_xyzw"]), [w, -w]])
                element = {"observation/image": _resize_with_pad(av, resize),
                           "observation/wrist_image": _resize_with_pad(wr, resize),
                           "observation/state": state.astype(np.float32), "prompt": str(instr)}
                chunk = np.asarray(policy.infer(element)["actions"])
                n_calls += 1
                for a in chunk[:replan]:
                    agent.step_raw([float(x) for x in a[:7]])
                    steps += 1
                if admin._admin("success_info").get("first_success_step") is not None:
                    out["end"] = "goal_reached"
                    break
        except BudgetExceeded:
            out["end"] = "step_budget"
        out["policy_calls"] = n_calls
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-3000:]
    finally:
        try:
            si = admin._admin("success_info")
            out["first_success_step"] = si.get("first_success_step")
            out["success"] = si.get("first_success_step") is not None
            out["success_at_end"] = bool(si.get("success_at_end"))
            out["steps_used"] = admin.state()["steps_used"]
            if task.benchmark == "libero_max":
                out["libero_max"] = admin._admin("max_info")
            out["video"] = admin._admin("save_video", str((run_dir / "reality.mp4").resolve()))
        except Exception as exc:  # noqa: BLE001
            out["eval_error"] = f"{type(exc).__name__}: {exc}"
        out["wall_s"] = round(time.time() - t0, 1)
        try:
            admin._admin("shutdown")
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        (run_dir / "result.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def batch(set_files: list[str], server: str, out: Path, gpus: list[str], per_gpu: int, replan: int) -> None:
    from rua_rsi.baselines.showharness import load_scenes

    out.mkdir(parents=True, exist_ok=True)
    scenes = [s for f in set_files for s in load_scenes(f)]
    for s in scenes:
        s["key"] = f"{s['set']}/{s['name']}"
    todo = [s for s in scenes if not (out / s["key"] / "result.json").exists()]
    print(f"[vla-batch] {len(scenes)} scenes, {len(todo)} to run", flush=True)
    free = [g for g in gpus for _ in range(per_gpu)]
    running: dict[str, tuple[subprocess.Popen, str]] = {}
    while todo or running:
        while todo and free:
            sc, g = todo.pop(0), free.pop(0)
            d = out / sc["key"]
            d.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, MUJOCO_EGL_DEVICE_ID=g)
            cmd = [sys.executable, "-m", "rua_rsi.baselines.openpi_vla", "episode", "--scene-json", json.dumps(sc),
                   "--server", server, "--out", str(d), "--replan", str(replan)]
            running[sc["key"]] = (subprocess.Popen(cmd, stdout=open(d / "episode.log", "w"), stderr=subprocess.STDOUT,
                                                    cwd=REPO_ROOT, env=env), g)
        time.sleep(3)
        for name, (p, g) in list(running.items()):
            if p.poll() is None:
                continue
            running.pop(name)
            free.append(g)
            r = out / name / "result.json"
            row = json.loads(r.read_text()) if r.exists() else {"error": "no result"}
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps({"name": name, "success": row.get("success"), "end": row.get("end"),
                                    "error": row.get("error"), "steps_used": row.get("steps_used")}) + "\n")
            done = [json.loads(l) for l in open(out / "results.jsonl")]
            print(f"[vla-batch] {name}: {row.get('success')} {row.get('end')} {str(row.get('error'))[:80]} | "
                  f"{sum(bool(d.get('success')) for d in done)}/{len(done)}", flush=True)


def main() -> None:
    from rua_rsi.baselines.showharness import _gpus

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("episode")
    e.add_argument("--scene-json", required=True)
    e.add_argument("--server", default="ws://localhost:8000")
    e.add_argument("--out", required=True)
    e.add_argument("--replan", type=int, default=5)
    b = sub.add_parser("batch")
    b.add_argument("--set", nargs="+", required=True)
    b.add_argument("--server", default="ws://localhost:8000")
    b.add_argument("--out", required=True)
    b.add_argument("--gpus", default="0")
    b.add_argument("--per-gpu", type=int, default=4)
    b.add_argument("--replan", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "episode":
        r = run_episode(json.loads(a.scene_json), a.server, Path(a.out), a.replan)
        print(json.dumps({k: r.get(k) for k in ("success", "end", "first_success_step", "steps_used", "error")}))
    else:
        batch(a.set, a.server, Path(a.out), _gpus(a.gpus), a.per_gpu, a.replan)


if __name__ == "__main__":
    main()
