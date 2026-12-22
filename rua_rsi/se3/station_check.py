"""Check the adapter on the station before the first trial (no task, a few centimetres of motion at most).

    python -m rua_rsi.se3.station_check --io station:station_io_template:StationIO --topdown-calib frames/topdown_t0_calib.json \\
        --out check/ [--wiggle] [--speed 0.3]

1. reads both arms and saves the three camera frames with the tool points from forward kinematics drawn in: in the overhead
   image the two crosses should sit on the two grippers (a few centimetres off is the known error of the overhead
   calibration; tens of centimetres means a joint order, sign or base-offset mismatch: stop and fix StationIO);
2. with ``--wiggle``: lifts each arm's tool 3 cm, opens and closes its gripper halfway, and goes back home, at ``--speed``,
   then reports how closely the joints tracked the commands.
"""

from __future__ import annotations

import argparse
import os
import sys
import json
from pathlib import Path

import numpy as np

from .robot_real import SE3Robot
from .station_reality import make_io


def draw(img: np.ndarray, uv: tuple[float, float], color: tuple[int, int, int]) -> np.ndarray:
    out = img.copy(); u, v = int(round(uv[0])), int(round(uv[1])); h, w = out.shape[:2]
    for d in range(-12, 13):
        for (x, y) in ((u + d, v), (u, v + d)):
            if 0 <= x < w and 0 <= y < h:
                out[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = color
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.se3.station_check")
    ap.add_argument("--io", required=True); ap.add_argument("--topdown-calib", required=True); ap.add_argument("--out", default="station_check")
    ap.add_argument("--wiggle", action="store_true"); ap.add_argument("--speed", type=float, default=0.3)
    a = ap.parse_args(argv)
    if sys.platform.startswith("linux") and str(getattr(a, "io", "")).startswith(("sim:", "twin:")):
        os.environ.setdefault("MUJOCO_GL", "egl")   # a simulated stand-in renders headless
    from PIL import Image
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    robot = SE3Robot(make_io(a.io), json.loads(Path(a.topdown_calib).read_text()), 400, log_path=out / "commands.jsonl", speed=a.speed)
    obs = robot.observe(); st = obs["state"]
    rep = {"state": {arm: {k: st[arm][k] for k in ("eef_pos", "yaw", "joints", "gripper_opening")} for arm in ("left", "right")}, "pixels": {}}
    for cam, c in obs["cameras"].items():
        img = c["rgb"]
        for arm, col in (("left", (40, 140, 255)), ("right", (255, 140, 40))):
            u, v, z = robot.world_to_pixel(cam, st[arm]["eef_pos"])
            rep["pixels"][f"{cam}:{arm}"] = [round(u, 1), round(v, 1), round(z, 3)]
            if z > 0:
                img = draw(img, (u, v), col)
        Image.fromarray(img).save(out / f"{cam}_tcp.png")
    if a.wiggle:
        res = {}
        for arm in ("left", "right"):
            p0 = np.array(st[arm]["eef_pos"])
            up = robot.move_to(p0 + [0, 0, 0.03], arm=arm, max_steps=60)
            robot.open_gripper(arm=arm, width=0.02, steps=10); robot.open_gripper(arm=arm, steps=10)
            res[arm] = {"lift": up}
        robot.go_home()
        q_err = {arm: float(np.max(np.abs(robot.q[arm] - robot.home[arm]))) for arm in ("left", "right")}
        rep["wiggle"] = {"moves": res, "home_joint_error_rad": q_err, "steps": robot.steps}
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str)[:3000])
    close = getattr(robot.io, "close", None)
    if close:
        close()


if __name__ == "__main__":
    main()
