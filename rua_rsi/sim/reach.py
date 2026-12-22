"""Reach check with the real arm's kinematics (10-20, a meta-harness simulator API): can a Franka Panda put the gripper,
pointing down, at these points? A fast geometric check, no physics.

    ./py -m rua_rsi.sim.reach --frames frames --xyz 0.10 0.25 0.93 --xyz -0.2 0.0 1.0

The base is placed from the gripper's start in ``frames/state_t0.json`` (the arm starts about 0.45 m in front of and 0.26 m
above its base). A point is reachable when the wrist (0.21 m above the fingertip centre for a downward grasp) is within
0.80 m of the shoulder (0.333 m above the base; the Panda's maximum reach is 0.855 m) and not inside the base column.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SHOULDER_Z, REACH, WRIST_ABOVE = 0.333, 0.80, 0.21


def base_from_state(state: dict) -> np.ndarray:
    e = np.asarray(state["eef_pos"], dtype=float)
    return e + np.array([-0.45, 0.0, -0.26])


def check(base: np.ndarray, xyz: np.ndarray) -> dict:
    shoulder = base + np.array([0.0, 0.0, SHOULDER_Z])
    wrist = np.asarray(xyz, dtype=float) + np.array([0.0, 0.0, WRIST_ABOVE])
    d = float(np.linalg.norm(wrist - shoulder))
    horiz = float(np.linalg.norm(np.asarray(xyz)[:2] - base[:2]))
    ok = d <= REACH and horiz >= 0.15
    return {"xyz": [round(float(v), 4) for v in xyz], "reachable": bool(ok), "wrist_to_shoulder_m": round(d, 3),
            "margin_m": round(REACH - d, 3), "horizontal_from_base_m": round(horiz, 3)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.sim.reach")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--xyz", nargs=3, type=float, action="append", required=True)
    a = ap.parse_args(argv)
    base = base_from_state(json.loads((Path(a.frames) / "state_t0.json").read_text()))
    print(json.dumps({"base_xyz": [round(float(v), 3) for v in base], "points": [check(base, p) for p in a.xyz]}, indent=1))


if __name__ == "__main__":
    main()
