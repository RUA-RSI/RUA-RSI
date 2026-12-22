"""Fidelity check of a world against the first frame: is the world the scene the camera saw?

Renders ``world.xml`` from the fixed camera at the photo's resolution (RGB, depth and a per-pixel object id) and
compares it with ``frames/<camera>_t0.png`` and its depth, object by object:

    missing      real pixels that stand above the table (an object is there) but no modelled object covers
    spurious     pixels a modelled object covers where the real scene shows bare table
    per object   silhouette IoU with the real pixels around it, median depth error, mean colour difference
    background   mean colour difference of the table and room (pixels with no object, real or modelled)
    image        SSIM of the whole image (robot excluded)
    physics      how far each free object moves and turns when the world runs 2 s with nothing touching it

Every check has a threshold; the world passes only when all of them hold. The robot is not part of the scene: its
pixels (the arms seen in the photo, the grippers in the render) are left out of every check.

    ./py -m rua_rsi.world.fidelity --world world.xml            # prints PASS / FAIL and every check; writes
                                                                  # fidelity.json and fidelity_overlay.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

THRESHOLDS = {
    "missing_frac": 0.03,          # of the real object pixels
    "spurious_frac": 0.03,         # of the modelled object pixels
    "object_iou": 0.85,            # every object with >= MIN_PX visible pixels
    "object_depth_median_m": 0.004,
    "object_colour_diff": 0.08,    # mean abs RGB difference, 0..1
    "background_colour_diff": 0.08,
    "image_ssim": 0.85,
    "settle_drift_m": 0.003,
    "settle_turn_deg": 2.0,
    "robot_colour_diff": 0.06,     # only when the world shows the arms (rua_rsi.robodojo.arms)
}
MIN_PX = 40
ROBOT_PREFIXES = ("gripper", "ee_target", "finger", "x5_")
ARM_PREFIX = ("arm_", "x5_")   # the arms drawn in the world: still (rua_rsi.robodojo.arms) or moving (.sim_arm)


def _top_body(model: Any, b: int) -> int:
    while int(model.body_parentid[b]) != 0:
        b = int(model.body_parentid[b])
    return b


def _render(model: Any, data: Any, cam: str, h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """As the simulators render (``SimRobot._render``, the images ``practice --compare`` shows): RGB with the photo
    backdrop (group 4) and, when photo materials are present, the scene lights off; depth of what the physics uses
    (collision primitives, group 3, without photo meshes or backdrop); geom ids of what is drawn (no backdrop)."""
    import mujoco

    r = mujoco.Renderer(model, h, w)
    rgb_opt, vis_opt, col_opt = mujoco.MjvOption(), mujoco.MjvOption(), mujoco.MjvOption()
    rgb_opt.geomgroup[4] = 1
    vis_opt.geomgroup[4] = 0
    col_opt.geomgroup[1], col_opt.geomgroup[3], col_opt.geomgroup[4] = 0, 1, 0
    photo = any((model.material(i).name or "").startswith("photo_") for i in range(model.nmat))
    saved = (model.light_active.copy(), model.vis.headlight.active, model.vis.headlight.ambient.copy(),
             model.vis.headlight.diffuse.copy())
    if photo:
        model.light_active[:] = 0
        model.vis.headlight.active = 1
        model.vis.headlight.ambient[:] = 0.05
        model.vis.headlight.diffuse[:] = 0.1
    r.update_scene(data, camera=cam, scene_option=rgb_opt)
    rgb = r.render().copy()
    model.light_active[:], model.vis.headlight.active = saved[0], saved[1]
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = saved[2], saved[3]
    r.enable_depth_rendering()
    r.update_scene(data, camera=cam, scene_option=col_opt)
    depth = r.render().copy()
    r.disable_depth_rendering()
    r.close()
    # ids must not be blended at edges: segmentation without multisampling
    samples = int(model.vis.quality.offsamples)
    model.vis.quality.offsamples = 0
    r = mujoco.Renderer(model, h, w)
    r.update_scene(data, camera=cam, scene_option=vis_opt)
    r.enable_segmentation_rendering()
    seg = r.render().copy()
    r.close()
    model.vis.quality.offsamples = samples
    return rgb, depth, seg


def _robot_pixels(pts: np.ndarray, frames: Path) -> np.ndarray:
    """The robot's own pixels in the photo: arm bases at the near edge, and each arm and gripper above its start
    position (from ``state_t0.json``). One-arm scenes leave the gripper region around ``eef_pos``."""
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    st = json.loads((frames / "state_t0.json").read_text()) if (frames / "state_t0.json").exists() else {}
    arms = [st[a]["eef_pos"] for a in ("left", "right") if isinstance(st.get(a), dict)] or \
        ([st["eef_pos"]] if st.get("eef_pos") else [])
    mask = np.zeros(x.shape, dtype=bool)
    if len(arms) == 2:
        mask |= y < -0.30
    for ex, ey, _ in arms:
        mask |= (np.abs(x - ex) < 0.12) & (y < ey + 0.04) & (z > 0.85)
    return mask


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    from scipy.ndimage import binary_dilation

    return binary_dilation(m, iterations=r) if r > 0 else m


def _wrist_report(model: Any, data: Any, frames: Path) -> dict[str, Any]:
    """Wrist photos vs the world's fixed cameras at the real wrist poses (``wrist_static``; report only)."""
    from PIL import Image
    from skimage.metrics import structural_similarity

    out = {}
    for cam in ("wrist", "wrist_left"):
        cams = [model.camera(i).name for i in range(model.ncam)]
        name = f"{cam}_static" if f"{cam}_static" in cams else cam   # the moving arms carry the wrist cameras
        if not (frames / f"{cam}_t0.png").exists() or name not in cams:
            continue
        real = np.asarray(Image.open(frames / f"{cam}_t0.png").convert("RGB"))
        rgb, md, _ = _render(model, data, name, *real.shape[:2])
        rd = np.load(frames / f"{cam}_t0_depth.npy")
        ok = np.isfinite(rd) & (md > 0) & (rd < 5)
        out[cam] = {"colour_diff": round(float(np.abs(real.astype(float) - rgb.astype(float)).mean() / 255), 4),
                    "ssim": round(float(structural_similarity(real, rgb, channel_axis=2, data_range=255)), 4),
                    "depth_median_m": round(float(np.median(np.abs(rd[ok] - md[ok]))), 4) if ok.any() else None}
        Image.fromarray(np.concatenate([real, rgb], axis=1)).save(frames.parent / f"fidelity_{cam}.png")
    return out


def check(world: Path, frames: Path, cam: str = "agentview", out_dir: Path | None = None) -> dict[str, Any]:
    import mujoco
    from PIL import Image
    from skimage.metrics import structural_similarity

    from ..perception import point_cloud
    from .init import estimate_table

    from ..robodojo.sim_arm import world_with_arms

    out_dir = out_dir or world.parent
    world = world_with_arms(world, frames)   # RoboDojo: with its arms in (they are the robot pixels of the photo)
    real = np.asarray(Image.open(frames / f"{cam}_t0.png").convert("RGB"))
    rd = np.load(frames / f"{cam}_t0_depth.npy")
    calib = json.loads((frames / f"{cam}_t0_calib.json").read_text())
    h, w = real.shape[:2]
    model = mujoco.MjModel.from_xml_path(str(world))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rgb, md, seg = _render(model, data, cam, h, w)

    # what each rendered pixel is: an object (top-level body id), the robot, or nothing (table, room)
    body_of = np.full(seg.shape[:2], -1, dtype=int)
    geom_px = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0)
    top_of_geom = np.array([_top_body(model, int(model.geom_bodyid[g])) for g in range(model.ngeom)])
    body_of[geom_px] = top_of_geom[seg[..., 0][geom_px]]
    is_arm_geom = np.array([(model.geom(g).name or "").startswith(ARM_PREFIX) for g in range(model.ngeom)])
    arm_px = np.zeros(seg.shape[:2], dtype=bool)
    if is_arm_geom.any():  # where the arms are, whatever is drawn in front of them: render the arms alone
        groups = model.geom_group.copy()
        model.geom_group[~is_arm_geom] = 5
        _, _, aseg = _render(model, data, cam, h, w)
        model.geom_group[:] = groups
        arm_px = aseg[..., 0] >= 0
    names = {b: model.body(b).name for b in np.unique(body_of) if b > 0}
    robot_bodies = {b for b, n in names.items() if n.startswith(ROBOT_PREFIXES)}
    object_bodies = {b for b, n in names.items() if b not in robot_bodies and n != "table"}

    pts = point_cloud(calib, rd, stride=1).reshape(h, w, 3)
    table = estimate_table(calib, rd)
    on_table = (np.abs(pts[..., 0] - table["cx"]) < table["hx"]) & (np.abs(pts[..., 1] - table["cy"]) < table["hy"])
    arms_modelled = bool(arm_px.sum() > 1000)
    # the robot's pixels: where the world draws the real arms (when it does), else an estimate from the gripper positions
    # (with the arms drawn, the robot is the arms plus the camera stand between their bases at the table's near edge)
    stand = (pts[..., 1] < -0.33) & (np.abs(pts[..., 0]) < 0.2)
    robot = ((_dilate(arm_px, 3) | stand) if arms_modelled else _robot_pixels(pts, frames)) | \
        np.isin(body_of, list(robot_bodies))
    real_obj = (pts[..., 2] > table["top_z"] + 0.006) & on_table & ~robot & np.isfinite(rd)
    rend_obj = np.isin(body_of, list(object_bodies)) & ~robot

    rep: dict[str, Any] = {"camera": cam, "image_hw": [h, w]}
    rep["missing_frac"] = round(float((real_obj & ~_dilate(rend_obj, 2)).sum() / max(1, real_obj.sum())), 4)
    rep["spurious_frac"] = round(float((rend_obj & ~_dilate(real_obj, 2)).sum() / max(1, rend_obj.sum())), 4)
    diff = np.abs(real.astype(float) - rgb.astype(float)).mean(axis=2) / 255
    objs: dict[str, Any] = {}
    for b in sorted(object_bodies):
        m = (body_of == b) & ~robot
        if m.sum() < MIN_PX:
            objs[names[b]] = {"visible_px": int(m.sum()), "judged": False}
            continue
        others = rend_obj & ~m
        r_o = real_obj & _dilate(m, 8) & ~others
        iou = float((m & r_o).sum() / max(1, (m | r_o).sum()))
        ok = m & np.isfinite(rd) & (md > 0)
        dep = float(np.median(np.abs(rd[ok] - md[ok]))) if ok.any() else None
        ys, xs = np.nonzero(m)
        objs[names[b]] = {"visible_px": int(m.sum()), "judged": True, "iou": round(iou, 3),
                          "depth_median_m": round(dep, 4) if dep is not None else None,
                          "colour_diff": round(float(diff[m].mean()), 3),
                          "pixel_box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]}
    rep["objects"] = objs
    bg = ~robot & ~real_obj & ~rend_obj
    rep["background_colour_diff"] = round(float(diff[bg].mean()), 4)
    rep["arms_modelled"] = arms_modelled
    if arms_modelled:  # the arms are part of the picture: the whole image counts, and the arms' own pixels are checked
        rep["robot_colour_diff"] = round(float(diff[arm_px].mean()), 4)
        rep["image_ssim"] = round(float(structural_similarity(real, rgb, channel_axis=2, data_range=255)), 4)
    else:
        keep = ~robot[..., None]
        rep["image_ssim"] = round(float(structural_similarity(np.where(keep, real, 0), np.where(keep, rgb, 0),
                                                              channel_axis=2, data_range=255)), 4)
    rep["wrist"] = _wrist_report(model, data, frames)

    # physics: free objects must stay where they are
    free = [model.jnt_bodyid[j] for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    free = [b for b in free if not model.body(int(b)).name.startswith(ROBOT_PREFIXES)]
    p0 = {b: data.xpos[b].copy() for b in free}
    q0 = {b: data.xquat[b].copy() for b in free}
    for _ in range(int(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    settle = {}
    for b in free:
        dq = abs(float(np.dot(q0[b], data.xquat[b])))
        settle[model.body(int(b)).name] = {"drift_m": round(float(np.linalg.norm(data.xpos[b] - p0[b])), 4),
                                           "turn_deg": round(float(np.degrees(2 * np.arccos(min(1.0, dq)))), 2)}
    rep["settle"] = settle

    # verdict
    fails = []
    for key in ("missing_frac", "spurious_frac", "background_colour_diff"):
        if rep[key] > THRESHOLDS[key]:
            fails.append(f"{key} {rep[key]} > {THRESHOLDS[key]}")
    if rep["image_ssim"] < THRESHOLDS["image_ssim"]:
        fails.append(f"image_ssim {rep['image_ssim']} < {THRESHOLDS['image_ssim']}")
    if arms_modelled and rep["robot_colour_diff"] > THRESHOLDS["robot_colour_diff"]:
        fails.append(f"robot_colour_diff {rep['robot_colour_diff']} > {THRESHOLDS['robot_colour_diff']}")
    for n, o in objs.items():
        if not o["judged"]:
            continue
        if o["iou"] < THRESHOLDS["object_iou"]:
            fails.append(f"{n}: iou {o['iou']} < {THRESHOLDS['object_iou']} (pixels {o['pixel_box']})")
        if o["depth_median_m"] is not None and o["depth_median_m"] > THRESHOLDS["object_depth_median_m"]:
            fails.append(f"{n}: depth error {o['depth_median_m']} m > {THRESHOLDS['object_depth_median_m']}")
        if o["colour_diff"] > THRESHOLDS["object_colour_diff"]:
            fails.append(f"{n}: colour diff {o['colour_diff']} > {THRESHOLDS['object_colour_diff']}")
    for n, s in settle.items():
        if s["drift_m"] > THRESHOLDS["settle_drift_m"] or s["turn_deg"] > THRESHOLDS["settle_turn_deg"]:
            fails.append(f"{n}: moves {s['drift_m']} m / turns {s['turn_deg']} deg when left alone")
    rep["thresholds"] = THRESHOLDS
    rep["fails"] = fails
    rep["verdict"] = "PASS" if not fails else "FAIL"

    # overlay: real photo, missing pixels red, spurious blue, failing objects outlined yellow
    ov = real.astype(float) * 0.6
    ov[real_obj & ~_dilate(rend_obj, 2)] = [255, 0, 0]
    ov[rend_obj & ~_dilate(real_obj, 2)] = [0, 90, 255]
    bad = {n for f in fails for n in [f.split(":")[0]] if n in objs}
    for b in object_bodies:
        if names[b] in bad:
            m = body_of == b
            ov[_dilate(m, 1) & ~m] = [255, 220, 0]
    Image.fromarray(np.concatenate([real, rgb, ov.clip(0, 255).astype(np.uint8)], axis=1)).save(out_dir / "fidelity_overlay.png")
    rep["overlay"] = "fidelity_overlay.png (photo | your world | missing = red, spurious = blue, failing objects = yellow)"
    (out_dir / "fidelity.json").write_text(json.dumps(rep, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.world.fidelity")
    ap.add_argument("--world", default="world.xml")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--camera", default="agentview")
    a = ap.parse_args()
    rep = check(Path(a.world).resolve(), Path(a.frames).resolve(), a.camera)
    short = {k: rep.get(k) for k in ("verdict", "fails", "missing_frac", "spurious_frac", "background_colour_diff",
                                     "image_ssim", "arms_modelled", "robot_colour_diff", "wrist", "overlay")}
    print(json.dumps(short, indent=1))


if __name__ == "__main__":
    main()
