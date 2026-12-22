"""Replay a recorded teleop episode (follower joints + grippers) in the twin and compare with the real recording.

    python -m rua_rsi.se3.hidden.replay --episode ex/task17 --task press_number --out replay17
Writes side-by-side frames (real | twin) for the three cameras, the twin's task check and a summary JSON.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

from . import tasks
from .reality import SE3Reality


def load_episode(ex: str) -> dict:
    z = np.load(os.path.join(ex, "signals.npz"))
    out = {}
    for a in ("left", "right"):
        # joints: the follower's measured positions; gripper: the leader's trigger (the command). The follower's measured
        # opening stops at the object's width, so commanding it would grip with no force.
        tg = z[f"arms__leader_{a}__gripper_pos__t"] / 1e9; g = z[f"arms__leader_{a}__gripper_pos"][:, 0]
        tq = z[f"arms__{a}__position__t"] / 1e9
        out[a] = (tq, z[f"arms__{a}__position"], np.interp(tq, tg, g))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames-every", type=float, default=0.0, help="save real|twin frames every N seconds (0: none)")
    ap.add_argument("--grid-video", help="write a real (top row) | twin (bottom row) video of the three cameras")
    ap.add_argument("--grid-every", type=float, default=0.1, help="seconds of the episode per video frame")
    a = ap.parse_args(argv)
    ep = load_episode(a.episode)
    T = min(ep["left"][0][-1], ep["right"][0][-1])
    env = SE3Reality(a.task, a.seed, max_steps=int(T / 0.05) + 50, record_every=1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    real_dirs = {c: sorted(glob.glob(os.path.join(a.episode, "frames", f"cameras_{c}_0", "*.jpg"))) for c in ("topdown", "wrist_left", "wrist_right")}
    real_t = {c: np.array([int(Path(f).name.split("_")[1].replace("ms.jpg", "")) / 1000 for f in fs]) for c, fs in real_dirs.items()}
    sim = env.sim
    # start in the recorded first pose
    q0 = {arm: ep[arm][1][0] for arm in ("left", "right")}
    for arm in ("left", "right"):
        sim.data.qpos[sim.qadr[arm]] = q0[arm]; sim.q_cmd[arm] = q0[arm].copy()
    import mujoco
    mujoco.mj_forward(sim.model, sim.data)
    sim.data.ctrl[sim.act["left"]] = q0["left"]; sim.data.ctrl[sim.act["right"]] = q0["right"]
    track = []
    next_frame = 0.0
    grid, next_grid = [], 0.0
    from PIL import Image
    t = 0.0
    from .. import station
    while t < T - 0.05:
        # stream the recorded 500 Hz joint positions into the 2 ms physics steps (one control step = 25 of them)
        for k in range(25):
            ts = t + (k + 1) * 0.002
            for arm in ("left", "right"):
                tt, Q, G = ep[arm]; i = min(np.searchsorted(tt, ts), len(tt) - 1)
                sim.data.ctrl[sim.act[arm]] = Q[i]
                sim.data.ctrl[sim.gact[arm]] = float(np.clip(G[i], 0, 1)) * station.GRIP_MAX
            mujoco.mj_step(sim.model, sim.data)
        t += 0.05
        sim.steps += 1
        env.task.update(sim)
        if sim.record_every and sim.steps % sim.record_every == 0:
            sim.frames.append(sim.render("topdown"))
        act = []
        for arm in ("left", "right"):
            tt, Q, G = ep[arm]; i = min(np.searchsorted(tt, t), len(tt) - 1)
            act += list(Q[i]) + [float(G[i])]
        tcp = {arm: sim.tcp(arm)[0].tolist() for arm in ("left", "right")}
        track.append({"t": round(t, 3), "tcp": tcp, "q_err": [float(np.max(np.abs(sim.data.qpos[sim.qadr[arm]] - act[0:6] if arm == "left" else sim.data.qpos[sim.qadr[arm]] - act[7:13]))) for arm in ("left", "right")]})
        if a.grid_video and t >= next_grid:
            next_grid += a.grid_every
            top, bot = [], []
            for c in ("topdown", "wrist_left", "wrist_right"):
                k = int(np.argmin(np.abs(real_t[c] - t)))
                top.append(np.asarray(Image.open(real_dirs[c][k]).convert("RGB").resize((320, 180))))
                bot.append(np.asarray(Image.fromarray(sim.render(c)).resize((320, 180))))
            grid.append(np.concatenate([np.concatenate(top, 1), np.concatenate(bot, 1)], 0))
        if a.frames_every and t >= next_frame:
            next_frame += a.frames_every
            row = []
            for c in ("topdown", "wrist_left", "wrist_right"):
                k = int(np.argmin(np.abs(real_t[c] - t)))
                real = np.asarray(Image.open(real_dirs[c][k]).convert("RGB"))
                row.append(np.concatenate([real, sim.render(c)], 0))
            Image.fromarray(np.concatenate(row, 1)).save(out / f"cmp_{t:06.2f}.jpg", quality=85)
    env.save_video(out / "twin_topdown.mp4", fps=20)
    if a.grid_video and grid:
        import imageio.v2 as imageio
        imageio.mimsave(a.grid_video, grid, fps=10, codec="libx264", quality=6, pixelformat="yuv420p", macro_block_size=8)
    res = {"task": a.task, "episode": a.episode, "duration_s": T, "steps": sim.steps, "success": env.success(),
           "details": env.success_info(), "max_joint_tracking_err_rad": float(max(max(x["q_err"]) for x in track))}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "track.json").write_text(json.dumps(track))
    print(json.dumps(res, default=str)[:3000])


if __name__ == "__main__":
    main()
