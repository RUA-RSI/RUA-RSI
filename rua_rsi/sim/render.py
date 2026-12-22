"""Simulator APIs of the meta-harness (10-20): render a world's cameras with a second simulator (Blender) and score
perception on the result.

    ./py -m rua_rsi.sim.render --world world.xml --out renders --tag b3 --light-seed 3 [--perturb-seed 2] [--engine blender|mujoco]

Writes, in the format of the real frames: ``<camera>_<tag>.png`` (Blender's path-traced RGB under randomized light, or
MuJoCo's own RGB), ``<camera>_<tag>_depth.npy`` and ``<camera>_<tag>_calib.json`` (MuJoCo, the same geometry),
``state_<tag>.json`` and ``truth_<tag>.json`` (the true positions of every object, to score perception against).
``rua_rsi.sim.frames_robot.FramesRobot(dir, tag)`` replays these frames as a robot whose ``observe()`` returns them, so a
perception skill can be run on them unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# the Blender env (bpy + mujoco, Python 3.11) next to the venvs: <data>/envs/blender, unless set explicitly
BLENDER_PY = os.environ.get("RUA_RSI_BLENDER_PYTHON") or str(Path(sys.prefix).resolve().parent.parent / "envs" / "blender" / "bin" / "python")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.sim.render")
    ap.add_argument("--world", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="b0")
    ap.add_argument("--engine", default="blender", choices=("blender", "mujoco"))
    ap.add_argument("--light-seed", type=int, default=0)
    ap.add_argument("--perturb-seed", type=int)
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--samples", type=int, default=24)
    a = ap.parse_args(argv)
    from ..reality.libero_env import save_observation
    from ..world.sim_robot import SimRobot

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = SimRobot(a.world, img_hw=a.res, max_steps=10_000, render=True)
    if a.perturb_seed is not None:
        sim.perturb(a.perturb_seed)
    obs = sim.observe()
    save_observation(obs, out, a.tag)  # MuJoCo RGB, depth, calibration, state
    truth = {n: np.round(sim.body_pos(n), 4).tolist() for n in sim.object_bodies()}
    (out / f"truth_{a.tag}.json").write_text(json.dumps(truth, indent=1))
    report = {"out": str(out), "tag": a.tag, "engine": a.engine, "cameras": list(obs["cameras"]), "objects": len(truth)}
    if a.engine == "blender":
        if not Path(BLENDER_PY).exists():
            report["error"] = "Blender is not installed here; MuJoCo's RGB was written instead"
        else:
            with tempfile.TemporaryDirectory() as td:
                qp = Path(td) / "qpos.npy"
                np.save(qp, sim.data.qpos.copy())
                script = Path(__file__).with_name("blender_rgb.py")
                p = subprocess.run([BLENDER_PY, str(script), "--world", str(Path(a.world).resolve()), "--qpos", str(qp), "--out", str(out),
                                    "--tag", a.tag, "--cameras", ",".join(obs["cameras"]), "--res", str(a.res),
                                    "--light-seed", str(a.light_seed), "--samples", str(a.samples)],
                                   capture_output=True, text=True, timeout=900, cwd=str(Path(a.world).resolve().parent))
                if p.returncode:
                    report["error"] = "Blender failed: " + (p.stderr or p.stdout)[-800:]
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
