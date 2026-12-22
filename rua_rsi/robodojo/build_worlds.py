"""RUA-RSI stage 1 (build-world) on RoboDojo scenes: can an agent build a MuJoCo world that matches the Isaac scene?

The scenes are the first frames the RoboDojo adapter already saved for each episode (``<run>/<task>_L<layout>/frames``,
from ``deploy.py``): RGB, depth and calibration of the head and both wrist cameras, and the robot state. No Isaac is
needed. For each scene this writes a scene folder (``scene.json`` + ``frames``; no ground truth: the adapter never
exports object poses), runs a build-world agent session in the sandbox (the ``build_world.md`` prompt, with the robot
described as the two-arm ARX X5) and scores the world with ``rua_rsi.stages.evaluate_world`` (rendered head camera vs
the real frame: depth error, PSNR / SSIM, settling).

    python -m rua_rsi.robodojo.build_worlds --frames-root $RUA_RSI_RD_WIN/runs/rd_direct_opus55_pilot \\
        --episodes cover_blocks_L0 press_by_number_L0 --out ~/project/rua_rsi/runs/rd_worlds --model claude-opus-5-5
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import time

import numpy as np

from ..backends import get_backend
from ..harness.workspace import prepare_workspace, prompt_text
from ..loop import AgentSpec, audit_agent_log
from ..sandbox import SandboxSpec
from ..stages import _write, evaluate_world

ROBOT_OLD = "A Franka Panda arm with a parallel gripper stands at a table."
ROBOT_NEW = ("A two-arm robot (ARX X5: two 6-joint arms, each with a parallel gripper) stands at the near edge of a "
             "table.")
CAMS_OLD = "`frames/wrist_t*.png`: the camera on the gripper."
CAMS_NEW = ("`frames/wrist_t*.png`: the camera on the right gripper; `frames/wrist_left_t*.png`: the camera on the left "
            "gripper.")
NAMES_OLD = "keep the names ee_target, gripper, ee_site, finger_left, finger_right and the agentview camera"
NAMES_NEW = ("keep the names of both grippers (ee_target, gripper, ee_site, finger_left, finger_right and the same with "
             "`_left` appended), the wrist and wrist_left cameras and the agentview camera")
ROBODOJO_NOTES = """
## This scene: two arms (ARX X5)
- Both arms are in the head camera's view at the near edge of the table (left arm at x < 0, right arm at x > 0). They
  are the robot, not objects: delete any segment or body that is part of an arm or gripper, and do not model the arms.
- The starter world (`init` / `auto`) puts two floating grippers where the real ones are (`state_t0.json`); keep them
  as placeholders. `fidelity` and `practice` replace them with RoboDojo's own two arms (model, drives and planner, in
  `world_x5.xml`), so the robot looks and moves as in RoboDojo; you never model the arms.
- The table top is at z of about 0.765; world x points right and y away from the robot in the head camera's image.
- The goal is a world that looks like the photo, not one whose outlines merely line up: each object's colour and
  texture, its exact shape and small parts (holes, handles, pegs, printed digits and labels), its size and height, and
  the room around the table (walls, floor, back panel). Keep refining until `compare_agentview.png` shows no
  difference you can still remove.
"""
FEEDBACK = """I scored your world against the head-camera photo (rendered at 640x480; the robot arms are excluded):
{scores}
Largest remaining differences (pixel boxes u0 v0 u1 v1 in agentview_t0.png, mean abs colour difference 0..1):
{hotspots}
Keep improving how the world looks and fits: colours and textures of every object, exact shapes and small parts, sizes
and heights, and the room background. Crop these regions in the photo and in your render, fix what differs, and re-run
`practice --compare` after each change. Keep `world.xml`, `goal.json` and `notes.md` up to date. Stop when you cannot
make it closer."""


def _scores_text(m: dict[str, Any]) -> str:
    return (f"- objects on the table: mean abs colour difference {m.get('objects_abs_diff')}\n"
            f"- whole image without the arms: mean abs difference {m.get('no_robot_abs_diff')}, "
            f"PSNR {m['no_robot']['psnr_db']} dB, SSIM {m['no_robot']['ssim']}\n"
            f"- depth: median error {round(1000 * (m.get('depth_median_m') or 0), 1)} mm")


def _hotspots(ws: Path, n: int = 5, cell: int = 40) -> str:
    from PIL import Image

    im = np.asarray(Image.open(ws / "compare_agentview.png").convert("RGB")).astype(float) / 255
    w = im.shape[1] // 3
    diff = np.abs(im[:, :w] - im[:, w:2 * w]).mean(axis=2)
    calib = json.loads((ws / "frames" / "agentview_t0_calib.json").read_text())
    depth = np.load(ws / "frames" / "agentview_t0_depth.npy")
    from ..perception import point_cloud

    pts = point_cloud(calib, depth, stride=1).reshape(depth.shape[0], depth.shape[1], 3)
    diff = np.where(_robot_mask(pts), 0.0, diff)
    cells = [(float(diff[v:v + cell, u:u + cell].mean()), u, v) for v in range(0, diff.shape[0], cell)
             for u in range(0, diff.shape[1], cell)]
    top = sorted(cells, reverse=True)[:n]
    return "\n".join(f"- {u} {v} {u + cell} {v + cell}: {d:.3f}" for d, u, v in top)


def _score_value(m: dict[str, Any]) -> float:
    return float(m.get("objects_abs_diff") or 0.0) + float(m.get("no_robot_abs_diff") or 0.0)


def make_scene(ep: Path, scenes: Path) -> Path:
    ready = json.loads((ep / "ready.json").read_text())
    scene = scenes / ep.name
    if scene.exists():
        shutil.rmtree(scene)
    (scene / "private").mkdir(parents=True)
    shutil.copytree(ep / "frames", scene / "frames")
    _write(scene / "scene.json", {"task": {"suite": "robodojo", "task_id": 0, "benchmark": "robodojo", "img_hw": 480},
                                  "robodojo": {"task": ready["task"], "layout": ready["layout"]},
                                  "instruction": ready["instruction"], "max_steps": ready["step_lim"],
                                  "steps_left": ready["max_steps"]})
    return scene


STRICT_FEEDBACK = """The acceptance test does not pass yet. `./py -m rua_rsi.world.fidelity --world world.xml` reports:
{fails}
(missing {missing}, spurious {spurious}, background {background}, image SSIM {ssim}; see `fidelity_overlay.png`.)
The world is not finished until `fidelity` prints PASS. Fix these, largest first, re-running `appearance` and `fidelity`
after each change, and keep `world.xml`, `goal.json` and `notes.md` up to date."""


def build_prompt_strict(instruction: str, minutes: int) -> str:
    from ..world.fidelity import THRESHOLDS as T

    text = prompt_text("build_world_strict.md")
    subs = {"robot_sentence": ROBOT_NEW, "wrist_sentence": CAMS_NEW, "scene_notes": ROBODOJO_NOTES.strip(),
            "robot_names": NAMES_NEW.removeprefix("keep the names of "), "instruction": instruction, "minutes": minutes,
            "missing_frac": T["missing_frac"], "spurious_frac": T["spurious_frac"], "object_iou": T["object_iou"],
            "object_depth_mm": round(1000 * T["object_depth_median_m"], 1), "object_colour_diff": T["object_colour_diff"],
            "background_colour_diff": T["background_colour_diff"], "image_ssim": T["image_ssim"],
            "settle_mm": round(1000 * T["settle_drift_m"], 1), "settle_deg": T["settle_turn_deg"]}
    for k, v in subs.items():
        text = text.replace("{" + k + "}", str(v))
    return text


def fidelity_in_sandbox(ws: Path, sandbox: SandboxSpec | None) -> dict[str, Any]:
    prefix = sandbox.prefix(ws) if sandbox is not None else []
    p = subprocess.run(prefix + ["./py", "-m", "rua_rsi.world.fidelity", "--world", "world.xml"], cwd=ws,
                       capture_output=True, text=True, timeout=1800)
    try:
        return json.loads((ws / "fidelity.json").read_text()) if p.returncode == 0 else {"error": p.stderr[-600:]}
    except (OSError, ValueError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def build_prompt(instruction: str, minutes: int) -> str:
    text = prompt_text("build_world.md")
    for old, new in ((ROBOT_OLD, ROBOT_NEW), (CAMS_OLD, CAMS_NEW), (NAMES_OLD, NAMES_NEW)):
        assert old in text, old
        text = text.replace(old, new)
    text = text.replace("## Tools", ROBODOJO_NOTES.strip() + "\n\n## Tools", 1)
    return text.replace("{instruction}", instruction).replace("{minutes}", str(minutes))


def _robot_mask(pts: np.ndarray) -> np.ndarray:
    """Rough pixels of the two ARX arms (not modelled in the worlds): near the bases, or high up at the sides."""
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    return (y < -0.30) | ((z > 0.85) & (np.abs(x) > 0.2) & (y < -0.10))


def rescore(scene: Path, ws: Path, sandbox: SandboxSpec | None) -> dict[str, Any]:
    """Head-camera match rendered at the camera's own 640x480 (``practice --compare``, the image the agent sees).

    ``stages.evaluate_world`` renders a square image and stretches it to 640x480, which shifts everything off the image
    centre sideways; this scores the agent's own comparison instead, over the whole image and over the objects on the
    table (real points more than 1 cm above the table, robot arms excluded)."""
    from PIL import Image

    from ..perception import point_cloud
    from ..stages import _image_metrics
    from ..world.init import estimate_table

    prefix = sandbox.prefix(ws) if sandbox is not None else []
    p = subprocess.run(prefix + ["./py", "-m", "rua_rsi.world.practice", "--world", "world.xml", "--compare"], cwd=ws,
                       capture_output=True, text=True, timeout=1800)
    try:
        rep = json.loads(p.stdout[p.stdout.index("{"):])
    except ValueError:
        return {"error": (p.stderr or p.stdout)[-600:]}
    av = (rep.get("compare") or {}).get("agentview") or {}
    out: dict[str, Any] = {k: av.get(k) for k in ("depth_mae_m", "depth_median_m", "depth_p90_m", "rgb_mean_abs_diff")}
    im = np.asarray(Image.open(ws / "compare_agentview.png").convert("RGB"))
    w = im.shape[1] // 3
    real, mine = im[:, :w], im[:, w:2 * w]
    calib = json.loads((ws / "frames" / "agentview_t0_calib.json").read_text())
    depth = np.load(ws / "frames" / "agentview_t0_depth.npy")
    pts = point_cloud(calib, depth, stride=1).reshape(depth.shape[0], depth.shape[1], 3)
    robot = _robot_mask(pts)
    objects = (pts[..., 2] > estimate_table(calib, depth)["top_z"] + 0.01) & ~robot
    out["image"] = _image_metrics(real, mine, None)
    out["no_robot"] = _image_metrics(np.where(robot[..., None], 0, real), np.where(robot[..., None], 0, mine), None)
    diff = np.abs(real.astype(float) - mine.astype(float)) / 255
    out["objects_abs_diff"] = round(float(diff[objects].mean()), 4) if objects.any() else None
    out["no_robot_abs_diff"] = round(float(diff[~robot].mean()), 4)
    shutil.copy(ws / "compare_agentview.png", ws / "rescore_compare_agentview.png")
    return out


def _quat_mat(q: list[float]) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def gt_score(gt_file: Path, ws: Path) -> dict[str, Any]:
    """Positions and sizes of the world's objects against RoboDojo's own (``deploy.ground_truth``, captured with
    ``RUA_RSI_RD_CAPTURE_ONLY=1``): objects matched by xy (``metrics.eval_world``), sizes from each object's oriented
    box in the world frame (``stages._size_errors``). The robot's camera stand is not a scene object."""
    from .. import metrics
    from ..stages import _size_errors

    g = json.loads(gt_file.read_text())
    gt, boxes = {}, {}
    for inst, o in (g.get("objects") or {}).items():
        if o.get("label") == "camera_stand" or not o.get("pos"):
            continue
        name = f"{o.get('label') or 'obj'}:{inst}"
        gt[name] = o["pos"]
        if o.get("bbox_vertices") and o.get("quat_wxyz"):
            v = np.asarray(o["bbox_vertices"]) @ _quat_mat(o["quat_wxyz"]).T
            boxes[name] = {"size": (v.max(0) - v.min(0)).round(4).tolist()}
    out = metrics.eval_world(ws / "world.xml", gt, {}, metrics.load_goal(ws))
    try:
        out["size_errors_cm"] = _size_errors(ws / "world.xml", out.get("matched") or [], boxes)
    except Exception as exc:  # noqa: BLE001
        out["size_error"] = f"{type(exc).__name__}: {exc}"
    return out


def build_one(scene: Path, out: Path, agent: AgentSpec, feedback_rounds: int = 0, strict: bool = False) -> dict[str, Any]:
    """One build-world session. With ``feedback_rounds``, each time the agent stops its world is scored and the result
    is sent back in the same session (the backend resumes a session at most 4 times). ``strict``: the
    ``build_world_strict.md`` prompt, and the gate is ``rua_rsi.world.fidelity``: the agent is sent back with the
    failing checks for as long as the world does not PASS. Otherwise the score is ``rescore`` with the worst image
    regions, until a round no longer improves it by 2 %."""
    info = json.loads((scene / "scene.json").read_text())
    run_dir = out / scene.name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    ws = run_dir / "workspace"
    prepare_workspace(ws, None, "robodojo")
    py = ws / "py"   # rendering on the CPU (WSL's default GL driver would use a Windows GPU: this box keeps them for others)
    py.write_text(py.read_text().replace('exec "', "export GALLIUM_DRIVER=llvmpipe\nexec \"", 1))
    shutil.copytree(scene / "frames", ws / "frames")
    minutes = max(5, int(agent.timeout_min * 0.8))
    prompt = (build_prompt_strict if strict else build_prompt)(info["instruction"], minutes)
    (run_dir / "prompt.md").write_text(prompt)
    sandbox = SandboxSpec.default() if agent.sandbox else None
    rounds: list[dict[str, Any]] = []

    def followup() -> str | None:
        if len(rounds) >= feedback_rounds or not (ws / "world.xml").exists():
            return None
        if strict:
            f = fidelity_in_sandbox(ws, sandbox)
            rounds.append({"fidelity": {k: f.get(k) for k in ("verdict", "fails", "missing_frac", "spurious_frac",
                                                              "background_colour_diff", "image_ssim", "error")},
                           "time": time.time()})
            if f.get("verdict") != "FAIL":
                return None
            return STRICT_FEEDBACK.format(fails="\n".join(f"- {x}" for x in f["fails"][:20]),
                                          missing=f["missing_frac"], spurious=f["spurious_frac"],
                                          background=f["background_colour_diff"], ssim=f["image_ssim"])
        m = rescore(scene, ws, sandbox)
        if "error" in m:
            rounds.append({"error": m["error"]})
            return None
        rounds.append({"match": m, "time": time.time()})
        if len(rounds) > 1 and "match" in rounds[-2] and \
                _score_value(m) > 0.98 * _score_value(rounds[-2]["match"]):
            return None
        return FEEDBACK.format(scores=_scores_text(m), hotspots=_hotspots(ws))

    kw: dict[str, Any] = {"auth": agent.auth, "model": agent.model, "timeout_s": agent.timeout_min * 60,
                          "effort": agent.reasoning_effort}
    backend = get_backend(agent.backend, **kw)
    backend.build_env(sandboxed=sandbox is not None)
    t0 = time.time()
    ares = backend.run(prompt, ws, images=[], log_path=run_dir / "agent_events.jsonl", meta_dir=run_dir / "agent",
                       sandbox=sandbox, followup=followup if feedback_rounds else None)
    res: dict[str, Any] = {"agent": {**agent.__dict__, "model": backend.model}, "agent_result": ares.to_json(),
                           "timings": {"agent_s": round(time.time() - t0 - ares.backoff_s, 1)},
                           "feedback_rounds": rounds,
                           "audit_hits": audit_agent_log([run_dir / "agent_events.jsonl"],
                                                         [str(ws), str(run_dir), "/workspace"])}
    res.update({"stage": "build_world", "scene": str(scene), **info["robodojo"]})
    try:
        res["world_eval"] = evaluate_world(scene, ws, sandbox)
    except Exception as exc:  # noqa: BLE001
        res["world_eval"] = {"error": f"{type(exc).__name__}: {exc}"}
    res["match"] = rescore(scene, ws, sandbox) if (ws / "world.xml").exists() else {"world_file": False}
    if (ws / "world.xml").exists():
        f = fidelity_in_sandbox(ws, sandbox)
        res["fidelity"] = {k: f.get(k) for k in ("verdict", "fails", "missing_frac", "spurious_frac",
                                                 "background_colour_diff", "image_ssim", "objects", "settle", "error")}
    _write(run_dir / "result.json", res)
    print(f"[worlds] {scene.name}: agent_ok={res['agent_result'].get('ok')} {res['timings']['agent_s']}s "
          f"match={res['match']}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.robodojo.build_worlds")
    ap.add_argument("--frames-root", required=True, help="a RoboDojo run root (episode folders with frames/ and ready.json)")
    ap.add_argument("--episodes", nargs="+", required=True, help="episode folder names, e.g. cover_blocks_L0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", default="claude")
    ap.add_argument("--auth", default="subscription")
    ap.add_argument("--model")
    ap.add_argument("--timeout-min", type=float, default=30.0)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--rescore", action="store_true", help="only re-score the worlds already built under --out")
    ap.add_argument("--feedback-rounds", type=int, default=0, help="score and send feedback when the agent stops (max 4)")
    ap.add_argument("--gt-root", help="with --rescore: a capture-only run root with <episode>/private/ground_truth_t0.json")
    ap.add_argument("--prompt", choices=("default", "strict"), default="default",
                    help="strict: build_world_strict.md with the fidelity acceptance test as the stopping rule and gate")
    a = ap.parse_args()
    root, out = Path(a.frames_root).expanduser(), Path(a.out).expanduser().resolve()
    if a.rescore:
        for e in a.episodes:
            ws = out / "build" / e / "workspace"
            m = rescore(out / "scenes" / e, ws, SandboxSpec.default())
            gt_file = Path(a.gt_root).expanduser() / e / "private" / "ground_truth_t0.json" if a.gt_root else None
            if gt_file is not None and gt_file.exists():
                m["gt"] = gt_score(gt_file, ws)
            f = fidelity_in_sandbox(ws, SandboxSpec.default())
            m["fidelity"] = {k: f.get(k) for k in ("verdict", "fails", "missing_frac", "spurious_frac",
                                                   "background_colour_diff", "image_ssim", "error")}
            _write(out / "build" / e / "match.json", m)
            print(f"[worlds] {e}: {json.dumps(m)}", flush=True)
        return
    scenes = [make_scene(root / e, out / "scenes") for e in a.episodes]
    agent = AgentSpec(backend=a.backend, auth=a.auth, model=a.model, mode="build_world", timeout_min=a.timeout_min)
    with ThreadPoolExecutor(max(1, a.parallel)) as pool:
        list(pool.map(lambda s: build_one(s, out / "build", agent, min(4, a.feedback_rounds), a.prompt == "strict"),
                      scenes))


if __name__ == "__main__":
    main()
