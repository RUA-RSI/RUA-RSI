"""The two ARX X5 arms of a RoboDojo scene, as they stand at t0, put into a world for its looks.

    ./py -m rua_rsi.robodojo.arms --world world.xml        # run after every `appearance` (which repaints the grippers)

The arms are RoboDojo's own robot model (``x5/X5A.xml``, converted from its ``X5A.urdf``; the wrist camera shells
converted from glTF to convex hulls) at RoboDojo's base poses, posed with the start joints in ``frames/state_t0.json``. They are visual only
(no collisions, no mass, fixed to the table) and painted with the head-camera photo, like ``appearance`` paints the
table: from the head camera the arms look as in the photo. The floating grippers the world's robot API moves stay
(names, joints, collisions) but are made invisible, since the arms already show the real grippers. Two fixed cameras,
``wrist_static`` and ``wrist_left_static``, are added at the real wrist cameras' t0 poses, so the wrist photos can be
compared too (``fidelity`` reports them).

Running it again replaces what it added before.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

X5_DIR = Path(__file__).parent / "x5"
BASES = {"left": ("-0.3 -0.45 0.765", "0.707 0 0 0.707"), "right": ("0.3 -0.45 0.765", "0.707 0 0 0.707")}
PREFIX = "arm_"
GRIPPER_BODIES = ("gripper", "gripper_left")
WRIST_CAMS = {"wrist": "wrist_static", "wrist_left": "wrist_left_static"}


def _prefixed(text: str, p: str) -> str:
    text = re.sub(r'name="([^"]+)"', lambda m: f'name="{p}{m.group(1)}"', text)
    return re.sub(r'mesh="([^"]+)"', lambda m: f'mesh="{p}{m.group(1)}"', text)


def posed_arms(frames: Path) -> Any:
    """Both arms at their bases and t0 joints: a MuJoCo model and data, visual geoms only."""
    import mujoco

    arm = (X5_DIR / "X5A.xml").read_text()
    assets = re.search(r"<asset>(.*?)</asset>", arm, re.S).group(1)
    body = re.search(r"<worldbody>(.*?)</worldbody>", arm, re.S).group(1)
    xml = (f'<mujoco><compiler angle="radian" meshdir="{X5_DIR}"/><asset>'
           + "".join(_prefixed(assets, a + "_") for a in BASES) + "</asset><worldbody>"
           + "".join(f'<body name="{a}_base" pos="{p}" quat="{q}">{_prefixed(body, a + "_")}</body>'
                     for a, (p, q) in BASES.items()) + "</worldbody></mujoco>")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    st = json.loads((frames / "state_t0.json").read_text())
    for a in BASES:
        for k, q in enumerate(st[a]["joints"][:6]):
            d.joint(f"{a}_joint{k + 1}").qpos[0] = q
        for j in ("joint7", "joint8"):
            d.joint(f"{a}_{j}").qpos[0] = 0.044 * float(st[a].get("gripper_reading") or 0.0)
    mujoco.mj_forward(m, d)
    return m, d


def _project_uv(calib: dict[str, Any], pts: np.ndarray) -> np.ndarray:
    R, c = np.asarray(calib["rot"]), np.asarray(calib["pos"])
    p = (pts - c) @ R
    z = np.maximum(-p[:, 2], 1e-6)
    u = calib["cx"] + calib["fx"] * p[:, 0] / z
    v = calib["cy"] - calib["fy"] * p[:, 1] / z
    return np.stack([u / calib["width"], 1.0 - v / calib["height"]], axis=1).clip(0, 1)


def _write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> None:
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts] + [f"vt {u:.6f} {v:.6f}" for u, v in uv]
    lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")


def strip(root: ET.Element) -> None:
    for parent in root.iter():
        for el in list(parent):
            if (el.get("name") or "").startswith(PREFIX) or el.get("name") in WRIST_CAMS.values():
                parent.remove(el)


def apply(world: Path, frames: Path) -> dict[str, Any]:
    import mujoco

    from PIL import Image

    world = Path(world).resolve()
    assets = world.parent / "assets"
    (assets / "arms").mkdir(parents=True, exist_ok=True)
    tree = ET.parse(world)
    root = tree.getroot()
    strip(root)
    tree.write(world)
    wm = mujoco.MjModel.from_xml_path(str(world))
    wd = mujoco.MjData(wm)
    mujoco.mj_forward(wm, wd)
    table = root.find("worldbody").find("body[@name='table']")
    if table is None:
        raise SystemExit("world.xml has no body named 'table'")
    t_pos, t_mat = wd.body("table").xpos.copy(), wd.body("table").xmat.reshape(3, 3).copy()

    calib = json.loads((frames / "agentview_t0_calib.json").read_text())
    Image.open(frames / "agentview_t0.png").convert("RGB").save(assets / "arms" / "photo.png")
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name=PREFIX + "tex", type="2d", file="assets/arms/photo.png")
    ET.SubElement(asset, "material", name=PREFIX + "mat", texture=PREFIX + "tex", emission="0.85", specular="0",
                  shininess="0", reflectance="0")

    m, d = posed_arms(frames)
    holder = table  # static geoms of the table body (a massless child body would not compile)
    n = 0
    for g in range(m.ngeom):
        if int(m.geom_contype[g]) != 0 or int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue  # the visual copy of each link only
        mid = int(m.geom_dataid[g])
        va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        verts = np.asarray(m.mesh_vert[va:va + vn], dtype=float)
        faces = np.asarray(m.mesh_face[fa:fa + fn], dtype=int)
        R, c = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        uv = _project_uv(calib, verts @ R.T + c)
        name = f"{PREFIX}{m.body(int(m.geom_bodyid[g])).name}_{g}"
        _write_obj(assets / "arms" / f"{name}.obj", verts, faces, uv)
        ET.SubElement(asset, "mesh", name=name, file=f"assets/arms/{name}.obj", inertia="shell")
        # the geom's pose in the table's frame
        lp = t_mat.T @ (c - t_pos)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (t_mat.T @ R).ravel())
        ET.SubElement(holder, "geom", name=name, type="mesh", mesh=name, material=PREFIX + "mat",
                      pos=" ".join(f"{x:.6f}" for x in lp), quat=" ".join(f"{x:.6f}" for x in q),
                      contype="0", conaffinity="0", group="1", density="0")
        n += 1

    # surfaces `appearance` made for table-top things without a body that are in fact the robot: the arms show it now
    links = np.array([d.xpos[b] for b in range(1, m.nbody)])
    removed = 0
    for parent in list(root.iter()):
        for el in list(parent):
            if el.tag != "geom" or not (el.get("name") or "").startswith("photo_unmodeled"):
                continue
            try:
                p = wd.geom(el.get("name")).xpos
            except KeyError:
                continue
            if np.min(np.linalg.norm(links - p, axis=1)) < 0.12:
                parent.remove(el)
                removed += 1

    # the floating grippers stay for the robot API, but out of sight
    hidden = 0
    for b in root.find("worldbody").iter("body"):
        if b.get("name") in GRIPPER_BODIES:
            for el in list(b.iter("geom")) + list(b.iter("site")):
                el.set("rgba", "0 0 0 0")
                el.attrib.pop("material", None)
                hidden += 1

    # fixed cameras at the real wrist cameras' t0 poses
    wb = root.find("worldbody")
    cams = []
    for cam, name in WRIST_CAMS.items():
        p = frames / f"{cam}_t0_calib.json"
        if not p.exists():
            continue
        c = json.loads(p.read_text())
        Rw = np.asarray(c["rot"])
        ET.SubElement(wb, "camera", name=name, pos=" ".join(f"{x:.6f}" for x in c["pos"]),
                      xyaxes=" ".join(f"{x:.6f}" for x in list(Rw[:, 0]) + list(Rw[:, 1])), fovy=f"{c['fovy_deg']:.4f}")
        cams.append(name)
    tree.write(world)
    mujoco.MjModel.from_xml_path(str(world))  # still compiles
    return {"arm_meshes": n, "gripper_parts_hidden": hidden, "robot_surfaces_removed": removed, "cameras": cams}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.robodojo.arms")
    ap.add_argument("--world", default="world.xml")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--remove", action="store_true", help="undo")
    a = ap.parse_args()
    if a.remove:
        tree = ET.parse(a.world)
        strip(tree.getroot())
        tree.write(a.world)
        print(json.dumps({"removed": True}))
        return
    print(json.dumps(apply(Path(a.world), Path(a.frames).resolve()), indent=1))


if __name__ == "__main__":
    main()
