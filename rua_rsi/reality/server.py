"""Reality server: owns the benchmark env in its own process.

Two keys guard the socket:
  * the *agent* key allows only the robot API (observe/move/gripper/...);
  * the *admin* key additionally allows evaluator calls (success, video, ground truth, shutdown).
The agent's policy runs in a separate process that only receives the agent key, so it cannot read
the task predicate or object poses.

All env calls run on the main thread: MuJoCo's EGL context belongs to the thread that created it.

Run:  python -m rua_rsi.reality.server --suite libero_object --task 0 --socket /tmp/x.sock \
          --agent-key-file a.key --admin-key-file b.key
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import traceback
from multiprocessing.connection import Listener
from pathlib import Path
from typing import Any

AGENT_METHODS = {
    "observe", "state", "move_to", "move_delta", "gripper", "open_gripper", "close_gripper",
    "wait", "step_raw", "info_public", "move_base", "move_base_by", "move_both", "go_home",
    "move_pose", "move_joints", "home", "set_camera_pose",   # the Franka station
}
ADMIN_METHODS = AGENT_METHODS | {"success", "success_info", "save_video", "debug_ground_truth", "debug_object_boxes",
                                 "debug_fixture_state", "goal_info", "info",
                                 "shutdown", "trace", "max_info"}
TRACED = AGENT_METHODS - {"state", "info_public"}
MAX_TRACE = 5000


def _trace_entry(env: Any, method: str, args: list, kwargs: dict, before: dict, ok: bool) -> dict[str, Any]:
    """One robot call made by the agent's code, with the privileged scene state after it (evaluator only)."""
    after = env.state()
    entry = {"method": method, "args": args if method != "observe" else [], "kwargs": kwargs, "ok": ok,
             "steps_before": before["steps_used"], "steps_after": after["steps_used"],
             "eef_before": before["eef_pos"], "eef_after": after["eef_pos"],
             "gripper_command": after["gripper_command"], "gripper_opening_m": after["gripper_opening_m"]}
    if method != "step_raw" or after["steps_used"] % 10 == 0:
        entry["objects"] = env.debug_ground_truth()
    return entry


def serve(env: Any, socket_path: str, agent_key: bytes, admin_key: bytes) -> None:
    from .libero_env import StepBudgetExceeded

    for p in (socket_path, socket_path + ".admin"):
        Path(p).unlink(missing_ok=True)
    listeners = {
        "agent": Listener(socket_path, family="AF_UNIX", authkey=agent_key),
        "admin": Listener(socket_path + ".admin", family="AF_UNIX", authkey=admin_key),
    }
    jobs: "queue.Queue[tuple[str, str, list, dict, dict, threading.Event]]" = queue.Queue()
    stop = threading.Event()
    trace: list[dict[str, Any]] = []

    def handle(conn: Any, role: str) -> None:
        allowed = ADMIN_METHODS if role == "admin" else AGENT_METHODS
        with conn:
            while not stop.is_set():
                try:
                    req = conn.recv()
                except (EOFError, OSError):
                    return
                method = req.get("method")
                if method not in allowed:
                    conn.send({"ok": False, "error": f"method {method!r} is not available"})
                    continue
                box: dict[str, Any] = {}
                done = threading.Event()
                jobs.put((role, method, req.get("args", []), req.get("kwargs", {}), box, done))
                done.wait()
                try:
                    conn.send(box["resp"])
                except (EOFError, OSError):
                    return

    def accept_loop(role: str) -> None:
        while not stop.is_set():
            try:
                conn = listeners[role].accept()
            except Exception:  # noqa: BLE001  (closed listener or wrong key)
                if stop.is_set():
                    return
                continue
            threading.Thread(target=handle, args=(conn, role), daemon=True).start()

    for role in listeners:
        threading.Thread(target=accept_loop, args=(role,), daemon=True).start()
    print(json.dumps({"ready": True, "socket": socket_path, "info": env.info()}), flush=True)

    while not stop.is_set():
        try:
            role, method, args, kwargs, box, done = jobs.get(timeout=0.5)
        except queue.Empty:
            continue
        traced = role == "agent" and method in TRACED and len(trace) < MAX_TRACE
        before = env.state() if traced else None
        try:
            if method == "trace":
                result = trace
            elif method == "shutdown":
                stop.set()
                result: Any = None
            elif method == "info_public":
                info = env.info()
                result = {k: info[k] for k in ("instruction", "max_steps", "img_hw")}
            else:
                result = getattr(env, method)(*args, **kwargs)
            box["resp"] = {"ok": True, "result": result}
        except StepBudgetExceeded as exc:
            box["resp"] = {"ok": False, "error": str(exc), "kind": "budget"}
        except Exception as exc:  # noqa: BLE001
            box["resp"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=4)}
        if traced:
            try:
                trace.append(_trace_entry(env, method, args, kwargs, before, box["resp"]["ok"]))
            except Exception:  # noqa: BLE001
                pass
        done.set()

    for lst in listeners.values():
        lst.close()
    env.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="libero")
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--task", default="0")  # an index for LIBERO; the task name for RoboCasa
    ap.add_argument("--init-index", type=int, default=0)
    ap.add_argument("--img-hw", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-arm", default="intervention", choices=("intervention", "control"),
                    help="libero_max: Dynamic (the event fires) or Base (no event)")
    ap.add_argument("--case-id", default=None, help="libero_max: the case the scene must be")
    ap.add_argument("--socket", required=True)
    ap.add_argument("--agent-key-file", required=True)
    ap.add_argument("--admin-key-file", required=True)
    a = ap.parse_args(argv)
    if a.benchmark == "libero_max":  # --task is the index into the case file (libero_max_env.load_case)
        from .libero_max_env import LiberoMaxReality

        env = LiberoMaxReality(int(a.task), a.max_arm, a.img_hw, a.max_steps, case_id=a.case_id)
    elif a.benchmark == "robocasa":
        from .robocasa_env import RoboCasaReality

        env = RoboCasaReality(a.suite, a.task, a.init_index, a.img_hw, a.seed, a.max_steps)
    elif a.benchmark == "franka_station":  # the real Franka station (or a stand-in world) through rua_rsi.franka.robot
        from ..franka.station_reality import FrankaStationReality

        env = FrankaStationReality()
    elif a.benchmark == "se3_station":  # the real SE3 station (or a stand-in world) through rua_rsi.se3.robot_real
        from ..se3.station_reality import SE3StationReality

        env = SE3StationReality()
    elif a.benchmark == "se3":  # the SE3 two-arm YAM station twin: --suite is the task (press_number / hanoi), --seed the layout
        from ..se3.hidden.reality import SE3Reality

        env = SE3Reality(a.suite, a.seed, a.img_hw, a.max_steps)
    elif a.benchmark == "sim":  # --suite is a sim task folder (an agent-built world), --seed its randomization
        from ..meta.sim_reality import SimReality

        env = SimReality(a.suite, a.seed, a.img_hw, a.max_steps)
    elif a.benchmark in ("libero", "libero_pro", "libero_plus"):
        from .libero_env import LiberoReality

        env = LiberoReality(a.suite, int(a.task), a.init_index, a.img_hw, a.seed, a.max_steps)
    else:
        sys.exit(f"unknown benchmark {a.benchmark!r}")
    serve(env, a.socket, Path(a.agent_key_file).read_bytes(), Path(a.admin_key_file).read_bytes())


if __name__ == "__main__":
    main()
