"""LIBERO smoke test without any LLM.

Checks that the env builds, frames/depth/calibration are consistent (projects privileged object
positions into the image and back-projects them with depth), and that move_to / gripper work.

    source ../rua_rsi_env.sh && python scripts/smoke_libero.py --suite libero_object --task 0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rua_rsi.perception import depth_at, pixel_to_world, world_to_pixel
from rua_rsi.reality.libero_env import LiberoReality, save_observation


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--out", default="runs/smoke_libero")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    env = LiberoReality(a.suite, a.task)
    report: dict = {"info": env.info(), "build_s": round(time.time() - t0, 1)}
    obs = env.observe()
    save_observation(obs, out, "t0")
    report["state_t0"] = obs["state"]

    # 1) geometry: project ground-truth object centres, compare depth there with the projected depth
    gt = env.debug_ground_truth()
    cam = obs["cameras"]["agentview"]
    checks = []
    for name, xyz in gt.items():
        u, v, d = world_to_pixel(cam["calib"], xyz)
        if not (0 <= u < cam["calib"]["width"] and 0 <= v < cam["calib"]["height"]):
            checks.append({"object": name, "visible": False})
            continue
        d_img = depth_at(cam["depth"], u, v, window=1)
        back = pixel_to_world(cam["calib"], u, v, d_img)
        checks.append({
            "object": name, "u": round(u, 1), "v": round(v, 1),
            "proj_depth": round(d, 3), "image_depth": round(d_img, 3),
            "surface_minus_centre_m": round(d - d_img, 3),
            "backproj_err_xy_m": round(float(np.linalg.norm(back[:2] - np.asarray(xyz)[:2])), 3),
        })
    report["geometry"] = checks

    # 2) control: move up 10 cm, then +5 cm in x, then back
    p0 = np.asarray(obs["state"]["eef_pos"])
    r1 = env.move_to(p0 + [0, 0, 0.10])
    r2 = env.move_to(p0 + [0.05, 0, 0.10])
    r3 = env.move_to(p0)
    report["control"] = {
        "start": p0.round(4).tolist(),
        "up10cm": r1, "x+5cm": r2, "back": r3,
    }
    report["gripper_closed"] = env.close_gripper()
    report["gripper_open"] = env.open_gripper()
    report["success_after_moves"] = env.success()
    report["steps_used"] = env.steps
    report["video"] = env.save_video(out / "smoke.mp4")
    save_observation(env.observe(), out, "end")
    env.close()
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
