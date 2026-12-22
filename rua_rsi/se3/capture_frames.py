"""Record a stage-1 task folder from a live station: the first frames of every camera, their calibration, the state.

This is RUA-RSI's whole input from a new real scene. The folder it writes is what stage 1 reads
(``python -m rua_rsi.se3.evolve_real one --task-dir tasks/my_task ...``):

    frames/<camera>_t0.png, _t1, _t2         RGB of every camera (no depth on the SE3 station)
    frames/<camera>_t<k>_calib.json          intrinsics and pose in the world frame (wrist cameras from the arm's joints)
    frames/state_t<k>.json                   both arms' state
    task.json                                {"task", "instruction", "max_steps", "source"}

It only observes (between frames the arms are held where they are). Two ways in:

1. A station you reach directly (the station link, your own StationIO, or a stand-in world):

       python -m rua_rsi.se3.capture_frames live --io remote:localhost:7071:link.key --out tasks/my_task \\
           --task my_task --instruction "Put the red block in the bowl." --max-steps 2400

2. Through the SE3 Labs SDK (the operator runs the station from the dashboard). This file is also a one-episode program:
   run it as the Direct baseline's program, then turn the trial into a task folder:

       POLICY=code/rua_rsi/se3/capture_frames.py MINUTES=2 ./run_se3.sh v2 press_number ROBODOJO-REAL-20
       python -m rua_rsi.se3.capture_frames from-trial trials/se3_direct_press_number_<time> --out tasks/robodojo_real_20 \\
           --task robodojo_real_20 --max-steps 3600

   (``v2 press_number`` only supplies a hand-over folder for the runner; the instruction is the one the station sent.)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def topdown_calib_from(path: Path) -> dict:
    """The overhead camera's calibration in the frames format (``frames/topdown_t0_calib.json``). Accepts that format, or
    the station asset format ``{"pos", "quat_wxyz_optical", "fovy"}`` (``assets/top_calib.json``), which it converts."""
    import mujoco
    import numpy as np

    from ..perception import make_calib
    from . import station

    c = json.loads(Path(path).read_text())
    if "rot" in c:
        return c
    Ropt = np.zeros(9)
    mujoco.mju_quat2Mat(Ropt, np.asarray(c["quat_wxyz_optical"], dtype=float))
    out = make_calib(station.W, station.H, float(c.get("fovy", station.FOVY)), c["pos"], Ropt.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]))
    out["source"] = f"converted from {Path(path).name} (the station's fitted overhead camera)"
    return out


def capture(io_spec: str, out: Path, task: str, instruction: str, max_steps: int, n_frames: int = 3, gap_s: float = 0.5,
            topdown_calib: Path | None = None) -> dict:
    from ..reality.libero_env import save_observation
    from .robot_real import SE3Robot
    from .station_reality import make_io

    top = topdown_calib_from(topdown_calib or Path(__file__).resolve().parent / "assets" / "top_calib.json")
    io = make_io(io_spec)
    try:
        robot = SE3Robot(io, top, max_steps)
        frames = out / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        cams: list[str] = []
        for k in range(n_frames):
            if k:
                time.sleep(gap_s)
            obs = robot.observe()
            save_observation(obs, frames, f"t{k}")
            for npy in frames.glob(f"*_t{k}_depth.npy"):   # the station has no depth (all NaN): do not hand the agent empty files
                npy.unlink()
            state = dict(obs["state"], source=f"live station, frame {k}")
            (frames / f"state_t{k}.json").write_text(json.dumps(state, indent=1))
            cams = sorted(obs["cameras"])
        meta = {"task": task, "instruction": instruction, "max_steps": int(max_steps),
                "source": f"live station via {io_spec.split(':', 1)[0]}, first {n_frames} frames", "cameras": cams}
        (out / "task.json").write_text(json.dumps({k: meta[k] for k in ("task", "instruction", "max_steps", "source")}, indent=1))
        return meta
    finally:
        close = getattr(io, "close", None)
        if close:
            close()


CAPTURED = "captured"   # where run(robot) writes, inside the trial's workspace


def run(robot) -> None:  # noqa: ANN001
    """As a one-episode program (``POLICY=.../capture_frames.py ./run_se3.sh ...``): save the first frames and stop."""
    from pathlib import Path as _P

    from rua_rsi.reality.libero_env import save_observation as _save

    out = _P(CAPTURED) / "frames"
    for k in range(3):
        if k:
            robot.wait(1)
        _save(robot.observe(), out, f"t{k}")
    for npy in out.glob("*_depth.npy"):
        npy.unlink()
    print(f"captured the first frames of every camera in {out.resolve()}")


def from_trial(trial: Path, out: Path, task: str, max_steps: int, instruction: str | None = None) -> dict:
    """A task folder from a capture episode run through the SDK (``run`` above as the program)."""
    import shutil

    src = trial / "workspace" / CAPTURED / "frames"
    if not (src / "topdown_t0.png").exists():
        raise SystemExit(f"no captured frames in {src}: was the episode run with POLICY=.../capture_frames.py?")
    if instruction is None:
        meta = trial / "se3_task.json"
        instruction = json.loads(meta.read_text()).get("instruction") if meta.exists() else None
        if not instruction:
            raise SystemExit("no instruction in the trial (se3_task.json); pass --instruction")
    shutil.copytree(src, out / "frames", dirs_exist_ok=True)
    t = {"task": task, "instruction": instruction.strip(), "max_steps": int(max_steps),
         "source": f"first frames of SE3 SDK episode {trial.name}"}
    (out / "task.json").write_text(json.dumps(t, indent=1))
    return t


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.se3.capture_frames", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("live", help="observe a station directly (station link, StationIO, or a stand-in)")
    lv.add_argument("--io", required=True, help="remote:<host>:<port>:<key file> | station:<module>:<Class> | sim:<scene.xml>:<frames>")
    lv.add_argument("--instruction", required=True)
    lv.add_argument("--frames", type=int, default=3)
    lv.add_argument("--topdown-calib", type=Path, help="the fixed camera's calibration, frames format or {pos, quat_wxyz_optical, fovy} "
                    "(default: the SE3 station's fitted one, rua_rsi/se3/assets/top_calib.json; recalibrate if the camera moved)")
    tr = sub.add_parser("from-trial", help="a task folder from an SDK episode that ran this file as its program")
    tr.add_argument("trial", type=Path)
    tr.add_argument("--instruction", help="default: the instruction the station sent (se3_task.json)")
    for x in (lv, tr):
        x.add_argument("--out", required=True, type=Path)
        x.add_argument("--task", required=True, help="a short name for the task")
        x.add_argument("--max-steps", type=int, default=2400,
                       help="the episode's control-step budget at full speed, 20 per second (the six recorded tasks: 2,400-5,600)")
    a = ap.parse_args(argv)
    if a.cmd == "live":
        print(json.dumps(capture(a.io, a.out, a.task, a.instruction, a.max_steps, a.frames, topdown_calib=a.topdown_calib)))
    else:
        print(json.dumps(from_trial(a.trial, a.out, a.task, a.max_steps, a.instruction)))


if __name__ == "__main__":
    main()
