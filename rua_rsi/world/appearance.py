"""Make a world look like the photo: camera-projected textures for the table, a backdrop and every object.

    ./py -m rua_rsi.world.appearance --world world.xml            # table + backdrop + objects (default)
    ./py -m rua_rsi.world.appearance --world world.xml --no-objects

The physics does not change. For each part we add a *visual-only* mesh (no collisions, no mass) whose texture
coordinates come from projecting its vertices into the real agentview camera, so from that camera the world
shows the real pixels wherever its geometry is right (and visibly wrong pixels where it is not, which makes
mistakes easy to spot in `practice --compare`):

  * table: a grid on the table top; pixels that are not table (objects, robot) are filled from nearby table pixels;
  * backdrop: a quad far behind the scene that shows the real background (walls, furniture); it is in geom
    group 4, which SimRobot renders in colour but leaves out of depth (so depth checks only see real geometry);
  * objects, `--objects mesh`: every object body, free or fixed (cabinets, stoves) and articulated parts
    (drawers, doors), gets a mesh of the real surface the camera saw: the depth pixels that fall inside the body's
    bounding box (the smallest box wins where boxes overlap), triangulated on the pixel grid and closed with walls
    down to the table, textured with the photo. The body's primitives stay for collisions but are hidden (group 3),
    and move the mesh with them. The default, `--objects photo`, paints each primitive with the photo instead (same
    shape as the collision geometry, so a wrong shape shows); bodies the camera barely sees fall back to that.

Things on the table the world has no body for (left-out objects, fixtures) are shown as visual-only surfaces from
depth (`--no-unmodeled` to skip); they do not collide.

`practice --compare` reports the depth error of the collision geometry separately (`collision_depth_mae_m`), so a
mesh that looks right cannot hide a misplaced primitive.

Run it again after moving or resizing objects: it removes its previous output first. Files go to assets/
next to world.xml. Reads frames/agentview_t0.png, its depth and calibration.
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from ..perception import point_cloud, world_to_pixel

PREFIX = "photo_"
PRIMS = ("box", "cylinder", "sphere", "capsule", "ellipsoid")


# ------------------------------------------------------------------------------------------- geometry
def _quat_to_mat(q: list[float]) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def prim_mesh(gtype: str, size: np.ndarray, n: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of a primitive in its own frame (MuJoCo size conventions)."""
    if gtype == "box":
        sx, sy, sz = size[:3]
        g = np.linspace(-1, 1, 7)
        verts, faces = [], []
        for axis in range(3):
            for sign in (-1, 1):
                base = len(verts)
                for a in g:
                    for b in g:
                        p = np.zeros(3)
                        p[axis] = sign
                        p[(axis + 1) % 3], p[(axis + 2) % 3] = a, b
                        verts.append(p * [sx, sy, sz])
                m = len(g)
                for i in range(m - 1):
                    for j in range(m - 1):
                        q = [base + i * m + j, base + (i + 1) * m + j, base + (i + 1) * m + j + 1, base + i * m + j + 1]
                        tri = [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
                        faces += tri if sign > 0 else [(t[0], t[2], t[1]) for t in tri]
        return np.array(verts), np.array(faces)
    if gtype in ("cylinder", "capsule"):
        r, h = size[0], size[1]
        rings = np.linspace(-h, h, 6)
        th = np.linspace(0, 2 * math.pi, n, endpoint=False)
        verts = [[r * math.cos(t), r * math.sin(t), z] for z in rings for t in th]
        faces = []
        for k in range(len(rings) - 1):
            for i in range(n):
                a, b = k * n + i, k * n + (i + 1) % n
                c, d = a + n, b + n
                faces += [(a, b, d), (a, d, c)]
        for z, flip in ((h, False), (-h, True)):  # caps (a capsule's ends are drawn flat; fine for texturing)
            ci = len(verts)
            verts.append([0, 0, z])
            for ring in (0.5, 1.0):
                for t in th:
                    verts.append([ring * r * math.cos(t), ring * r * math.sin(t), z])
            for i in range(n):
                inner_a, inner_b = ci + 1 + i, ci + 1 + (i + 1) % n
                outer_a, outer_b = ci + 1 + n + i, ci + 1 + n + (i + 1) % n
                tris = [(ci, inner_a, inner_b), (inner_a, outer_a, outer_b), (inner_a, outer_b, inner_b)]
                faces += [(t[0], t[2], t[1]) for t in tris] if flip else tris
        return np.array(verts, dtype=float), np.array(faces)
    # sphere / ellipsoid
    rx = size[0]
    ry = size[1] if gtype == "ellipsoid" else rx
    rz = size[2] if gtype == "ellipsoid" else rx
    lat = np.linspace(0, math.pi, n // 2 + 1)
    lon = np.linspace(0, 2 * math.pi, n, endpoint=False)
    verts = [[rx * math.sin(a) * math.cos(b), ry * math.sin(a) * math.sin(b), rz * math.cos(a)] for a in lat for b in lon]
    faces = []
    for k in range(len(lat) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            c, d = a + n, b + n
            faces += [(a, c, d), (a, d, b)]
    return np.array(verts), np.array(faces)


def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> None:
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    lines += [f"vt {u:.6f} {v:.6f}" for u, v in uv]
    lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")


def project_uv(calib: dict[str, Any], world_pts: np.ndarray) -> np.ndarray:
    uv = []
    for p in world_pts:
        u, v, d = world_to_pixel(calib, p)
        if not (np.isfinite(u) and np.isfinite(v)) or d <= 0:
            u, v = calib["cx"], calib["cy"]
        uv.append([(u + 0.5) / calib["width"], 1.0 - (v + 0.5) / calib["height"]])
    return np.clip(np.array(uv), 0.0, 1.0)


# ------------------------------------------------------------------------------------------- textures
def table_texture(rgb: np.ndarray, depth: np.ndarray, calib: dict[str, Any], top_z: float) -> np.ndarray:
    """The photo with every non-table pixel replaced by the nearest table pixel."""
    from scipy import ndimage

    pts = point_cloud(calib, depth, stride=1).reshape(depth.shape[0], depth.shape[1], 3)
    table = np.abs(pts[..., 2] - top_z) < 0.008
    table = ndimage.binary_erosion(table, iterations=4)  # drop thin bands (e.g. where the robot base meets the table)
    if table.sum() < 100:
        return rgb.copy()
    # things standing on the table (the robot's pedestal, object bottoms) are at table height where they touch it:
    # drop pixels whose colour is far from the table's own colours
    col = rgb.astype(float)
    med = np.median(col[table], axis=0)
    dev = np.abs(col - med).sum(-1)
    thr = 1.5 * np.percentile(dev[table], 95)
    keep = ndimage.binary_erosion(table & (dev < thr), iterations=2)
    if keep.sum() > 0.5 * table.sum():
        table = keep
    _, (iy, ix) = ndimage.distance_transform_edt(~table, return_indices=True)
    return rgb[iy, ix]


def pixel_points(calib: dict[str, Any], depth: np.ndarray) -> np.ndarray:
    """(H, W, 3) world point of every pixel (NaN where depth is invalid)."""
    h, w = depth.shape[:2]
    vs, us = np.mgrid[0:h, 0:w]
    d = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(float)
    cam = np.stack([(us - calib["cx"]) / calib["fx"] * d, -(vs - calib["cy"]) / calib["fy"] * d, -d], -1)
    return cam @ np.asarray(calib["rot"]).T + np.asarray(calib["pos"])


def body_box(model: Any, data: Any, bid: int) -> tuple[np.ndarray, np.ndarray] | None:
    """World-axis bounding box of a body's own geoms (not its children), photo meshes excluded."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != bid or (model.geom(g).name or "").startswith(PREFIX):
            continue
        c, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
        R = data.geom_xmat[g].reshape(3, 3)
        cw = data.geom_xpos[g] + R @ c
        ext = np.abs(R) @ half
        lo, hi = np.minimum(lo, cw - ext), np.maximum(hi, cw + ext)
    return (lo, hi) if np.all(np.isfinite(lo)) else None


def assign_pixels(pts: np.ndarray, boxes: dict[int, tuple[np.ndarray, np.ndarray]], top_z: float,
                  margin: float = 0.012) -> np.ndarray:
    """Body id owning each pixel (-1: none): pixels above the table inside a body's box; the smallest box wins."""
    owner = np.full(pts.shape[:2], -1)
    best = np.full(pts.shape[:2], np.inf)
    above = np.isfinite(pts[..., 2]) & (pts[..., 2] > top_z + 0.004)
    for bid, (lo, hi) in boxes.items():
        lo_m, hi_m = lo - margin, hi + margin
        inside = above & np.all((pts >= lo_m) & (pts <= hi_m), axis=-1)
        vol = float(np.prod(np.maximum(hi - lo, 1e-3)))
        take = inside & (vol < best)
        owner[take], best[take] = bid, vol
    return owner


def surface_mesh(pts: np.ndarray, mask: np.ndarray, top_z: float, max_vertices: int = 9000,
                 max_jump: float = 0.02) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Triangulate the masked pixels on the image grid (skipping depth jumps) and close the surface with walls down
    to the table. Returns world vertices, faces (both windings) and photo UVs."""
    h, w = mask.shape
    n = int(mask.sum())
    if n < 40:
        return None
    s = max(1, int(math.ceil(math.sqrt(n / max_vertices))))
    vs, us = np.mgrid[0:h:s, 0:w:s]
    m = mask[vs, us]
    idx = -np.ones(m.shape, dtype=int)
    idx[m] = np.arange(int(m.sum()))
    verts = pts[vs, us][m]
    uv = np.stack([(us[m] + 0.5) / w, 1.0 - (vs[m] + 0.5) / h], 1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    faces = []
    for tri in ((a, c, d), (a, d, b)):
        ok = np.all([t >= 0 for t in tri], axis=0)
        f = np.stack([t[ok] for t in tri], 1)
        z = verts[f][..., 2]
        dist = np.linalg.norm(verts[f] - verts[f].mean(1, keepdims=True), axis=-1).max(1)
        faces.append(f[(dist < max_jump) & np.all(np.isfinite(z), 1)])
    faces = np.concatenate(faces) if faces else np.zeros((0, 3), int)
    if len(faces) < 10:
        return None
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    uniq, count = np.unique(edges, axis=0, return_counts=True)
    border = uniq[count == 1]
    bverts = np.unique(border)
    low = verts[bverts].copy()
    low[:, 2] = np.minimum(low[:, 2], top_z)
    remap = {int(v): len(verts) + k for k, v in enumerate(bverts)}
    walls = [(int(e0), int(e1), remap[int(e1)]) for e0, e1 in border] + [(int(e0), remap[int(e1)], remap[int(e0)]) for e0, e1 in border]
    verts = np.concatenate([verts, low])
    uv = np.concatenate([uv, uv[bverts]])
    faces = np.concatenate([faces, np.array(walls, dtype=int).reshape(-1, 3)])
    faces = np.concatenate([faces, faces[:, ::-1]])  # both windings: seen from the wrist camera too
    return verts, faces, np.clip(uv, 0, 1)


# ------------------------------------------------------------------------------------------- MJCF edits
def _asset(root: ET.Element) -> ET.Element:
    a = root.find("asset")
    if a is None:
        a = ET.Element("asset")
        root.insert(1, a)
    return a


def strip(root: ET.Element) -> None:
    """Remove everything an earlier run of this tool added, and unhide the primitives it hid (group 3 geoms in a
    body that also holds one of its photo_ meshes)."""
    for body in root.iter("body"):
        kids = list(body)
        if any(k.tag == "geom" and k.get("name", "").startswith(PREFIX) for k in kids):
            for g in kids:
                if g.tag == "geom" and g.get("group") == "3" and not g.get("name", "").startswith(PREFIX):
                    g.attrib.pop("group")
    for parent in root.iter():
        for child in list(parent):
            if child.get("name", "").startswith(PREFIX):
                parent.remove(child)
            elif child.get("material", "").startswith(PREFIX):
                child.attrib.pop("material")


def apply(world: Path, frames: Path, table: bool = True, backdrop: bool = True, objects: bool | str = True,
          unmodeled: bool = True) -> dict[str, Any]:
    """objects: "photo" (default, also True: texture the primitives), "mesh" (surfaces from depth) or False."""
    objects = "photo" if objects is True else objects
    import mujoco
    from PIL import Image

    world = Path(world).resolve()
    assets = world.parent / "assets"
    assets.mkdir(exist_ok=True)
    calib = json.loads((frames / "agentview_t0_calib.json").read_text())
    rgb = np.asarray(Image.open(frames / "agentview_t0.png").convert("RGB"))
    depth = np.load(frames / "agentview_t0_depth.npy")
    tree = ET.parse(world)
    root = tree.getroot()
    strip(root)
    tree.write(world)  # clean copy, so the model below has no stale photo geoms

    model = mujoco.MjModel.from_xml_path(str(world))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    asset = _asset(root)
    Image.fromarray(rgb).save(assets / "photo_agentview.png")
    rel = lambda p: str(Path(p).relative_to(world.parent))  # noqa: E731
    ET.SubElement(asset, "texture", name=PREFIX + "tex", type="2d", file=rel(assets / "photo_agentview.png"))
    ET.SubElement(asset, "material", name=PREFIX + "mat", texture=PREFIX + "tex", emission="0.85", specular="0", shininess="0", reflectance="0")
    wb = root.find("worldbody")
    report: dict[str, Any] = {"table": False, "backdrop": False, "objects": [], "meshes": [], "unmodeled": 0}
    vis = {"contype": "0", "conaffinity": "0", "group": "1", "density": "0"}

    if table:
        gid = next((g for g in range(model.ngeom) if model.geom(g).name == "table_top"), None)
        if gid is not None:
            c, R, s = data.geom_xpos[gid], data.geom_xmat[gid].reshape(3, 3), model.geom_size[gid]
            top = float(c[2] + s[2])
            n = 48
            gx, gy = np.meshgrid(np.linspace(-s[0], s[0], n), np.linspace(-s[1], s[1], n))
            local = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, s[2] + 0.0006)], 1)
            world_pts = local @ R.T + c
            faces = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1) for i in range(n - 1) for j in range(n - 1)]
            faces += [(i * n + j, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(n - 1) for j in range(n - 1)]
            write_obj(assets / "photo_table.obj", world_pts, np.array(faces), project_uv(calib, world_pts))
            Image.fromarray(table_texture(rgb, depth, calib, top)).save(assets / "photo_table.png")
            ET.SubElement(asset, "texture", name=PREFIX + "table_tex", type="2d", file=rel(assets / "photo_table.png"))
            ET.SubElement(asset, "material", name=PREFIX + "table_mat", texture=PREFIX + "table_tex", emission="0.85", specular="0")
            ET.SubElement(asset, "mesh", name=PREFIX + "table_mesh", file=rel(assets / "photo_table.obj"), inertia="shell")
            ET.SubElement(wb, "geom", name=PREFIX + "table", type="mesh", mesh=PREFIX + "table_mesh", material=PREFIX + "table_mat", **vis)
            report["table"] = True

    if backdrop:
        d = depth[np.isfinite(depth) & (depth > 0)]
        dist = float(min(np.percentile(d, 97) + 0.3, 6.0))
        corners = []
        for u, v in ((-0.1, -0.1), (1.1, -0.1), (1.1, 1.1), (-0.1, 1.1)):
            px, py = u * calib["width"], v * calib["height"]
            x = (px - calib["cx"]) / calib["fx"] * dist
            y = -(py - calib["cy"]) / calib["fy"] * dist
            corners.append(np.asarray(calib["pos"]) + np.asarray(calib["rot"]) @ np.array([x, y, -dist]))
        corners = np.array(corners)
        uv = np.array([[-0.1, 1.1], [1.1, 1.1], [1.1, -0.1], [-0.1, -0.1]])
        write_obj(assets / "photo_backdrop.obj", corners, np.array([(0, 2, 1), (0, 3, 2), (0, 1, 2), (0, 2, 3)]), np.clip(uv, 0, 1))
        ET.SubElement(asset, "mesh", name=PREFIX + "backdrop_mesh", file=rel(assets / "photo_backdrop.obj"), inertia="shell")
        ET.SubElement(wb, "geom", name=PREFIX + "backdrop", type="mesh", mesh=PREFIX + "backdrop_mesh", material=PREFIX + "mat",
                      **{**vis, "group": "4"})  # group 4: SimRobot draws it in colour but not in depth
        report["backdrop"] = round(dist, 2)

    # the gripper in the colours of the real Panda hand (light grey hand, dark fingers); the photo carries the
    # lighting, so these materials glow a little instead of relying on the scene lights
    ET.SubElement(asset, "material", name=PREFIX + "hand", rgba="0.85 0.85 0.85 1", emission="0.7", specular="0.2")
    ET.SubElement(asset, "material", name=PREFIX + "finger", rgba="0.3 0.3 0.3 1", emission="0.7", specular="0.2")
    for body in wb.iter("body"):
        if body.get("name") in ("gripper", "gripper_left"):
            for g in body.iter("geom"):
                if g.get("contype") != "0" or g.get("name", "").startswith("finger") or g.get("name") == "palm":
                    finger = "finger" in g.get("name", "")
                    g.set("material", PREFIX + ("finger" if finger else "hand"))
                    g.set("rgba", "0.3 0.3 0.3 1" if finger else "0.85 0.85 0.85 1")  # a geom's own rgba wins over its material's

    if objects:
        bodies = {b.get("name"): b for b in wb.iter("body") if b.get("name")}
        skip = ("world", "table", "gripper", "ee_target", "gripper_left", "ee_target_left")
        cand = [bid for bid in range(1, model.nbody) if model.body(bid).name in bodies
                and model.body(bid).name not in skip and not model.body(bid).name.startswith("finger")]
        meshed: set[int] = set()
        if objects == "mesh":
            tid = next((g for g in range(model.ngeom) if model.geom(g).name == "table_top"), None)
            top_z = float(data.geom_xpos[tid][2] + model.geom_size[tid][2]) if tid is not None else float(np.nanpercentile(depth, 50))
            pts = pixel_points(calib, depth)
            boxes = {bid: bb for bid in cand if (bb := body_box(model, data, bid)) is not None}
            owner = assign_pixels(pts, boxes, top_z)
            for bid in boxes:
                mesh = surface_mesh(pts, owner == bid, top_z)
                if mesh is None:
                    continue
                verts, faces, uv = mesh
                name = model.body(bid).name
                local = (verts - data.xpos[bid]) @ data.xmat[bid].reshape(3, 3)
                mname = f"{PREFIX}{name}_surface"
                write_obj(assets / f"{mname}.obj", local, faces, uv)
                ET.SubElement(asset, "mesh", name=mname + "_mesh", file=rel(assets / f"{mname}.obj"), inertia="shell")
                el = bodies[name]
                for g in el.findall("geom"):
                    if not g.get("name", "").startswith(PREFIX):
                        g.set("group", "3")
                el.append(ET.Element("geom", {"name": mname, "type": "mesh", "mesh": mname + "_mesh", "material": PREFIX + "mat", **vis}))
                meshed.add(bid)
                report["meshes"].append(name)
        for bid in cand:
            body = model.body(bid)
            if bid in meshed:
                continue
            name = body.name
            el = bodies[name]
            prim_els = [g for g in el.findall("geom") if (g.get("type") or "sphere") in PRIMS and g.get("group") not in ("3",)
                        and not g.get("name", "").startswith(PREFIX)]
            body_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid and model.geom_type[g] in
                          (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE,
                           mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID)]
            if not prim_els or len(prim_els) != len(body_geoms):
                continue  # cannot pair XML geoms with compiled ones safely
            for k, (gel, gid) in enumerate(zip(prim_els, body_geoms)):
                gtype = {0: "plane", 2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box"}.get(int(model.geom_type[gid]), "box")
                local, faces = prim_mesh(gtype, np.array(model.geom_size[gid]))
                R, c = data.geom_xmat[gid].reshape(3, 3), data.geom_xpos[gid]
                uv = project_uv(calib, local @ R.T + c)
                mname = f"{PREFIX}{name}_{k}"
                write_obj(assets / f"{mname}.obj", local, faces, uv)
                ET.SubElement(asset, "mesh", name=mname + "_mesh", file=rel(assets / f"{mname}.obj"), inertia="shell")
                attrs = {"name": mname, "type": "mesh", "mesh": mname + "_mesh", "material": PREFIX + "mat", **vis}
                for key in ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis", "fromto"):
                    if gel.get(key) is not None and key != "fromto":
                        attrs[key] = gel.get(key)
                if gel.get("fromto") is not None:  # place the mesh where MuJoCo put the primitive (body frame)
                    bpos, bmat = data.xpos[bid], data.xmat[bid].reshape(3, 3)
                    attrs["pos"] = " ".join(f"{x:.6f}" for x in bmat.T @ (c - bpos))
                    rel_m = bmat.T @ R
                    q = np.zeros(4)
                    mujoco.mju_mat2Quat(q, rel_m.ravel())
                    attrs["quat"] = " ".join(f"{x:.6f}" for x in q)
                el.append(ET.Element("geom", attrs))
                gel.set("group", "3")
            report["objects"].append(name)
    if unmodeled:
        # things on the table that the world has no body for (objects left out, fixtures): their visible surface as a
        # visual-only mesh, so the world looks complete. They do not collide; `practice --compare` (collision depth)
        # still shows them as missing.
        from .objects import segment

        tid = next((g for g in range(model.ngeom) if model.geom(g).name == "table_top"), None)
        if tid is not None:
            top_z = float(data.geom_xpos[tid][2] + model.geom_size[tid][2])
            pts = pixel_points(calib, depth)
            skip = ("world", "table", "gripper", "ee_target", "gripper_left", "ee_target_left")
            boxes = {bid: bb for bid in range(1, model.nbody) if model.body(bid).name not in skip
                     and not (model.body(bid).name or "").startswith("finger") and (bb := body_box(model, data, bid)) is not None}
            owner = assign_pixels(pts, boxes, top_z, margin=0.02)
            try:
                _, labels = segment(frames, return_labels=True)
            except Exception:  # noqa: BLE001
                labels = np.zeros(depth.shape, dtype=int)
            for k in range(1, int(labels.max()) + 1):
                mask = (labels == k) & (owner < 0)
                if mask.sum() < 80:
                    continue
                mesh = surface_mesh(pts, mask, top_z)
                if mesh is None:
                    continue
                verts, faces, uv = mesh
                mname = f"{PREFIX}unmodeled_{k}"
                write_obj(assets / f"{mname}.obj", verts, faces, uv)
                ET.SubElement(asset, "mesh", name=mname + "_mesh", file=rel(assets / f"{mname}.obj"), inertia="shell")
                ET.SubElement(wb, "geom", name=mname, type="mesh", mesh=mname + "_mesh", material=PREFIX + "mat", **vis)
                report["unmodeled"] += 1
    ET.indent(tree, space="  ")
    tree.write(world)
    mujoco.MjModel.from_xml_path(str(world))  # must still compile
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.world.appearance")
    ap.add_argument("--world", default="world.xml")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--no-table", action="store_true")
    ap.add_argument("--no-backdrop", action="store_true")
    ap.add_argument("--no-objects", action="store_true")
    ap.add_argument("--objects", choices=["photo", "mesh"], default="photo",
                    help="photo: paint the primitives with the photo (default); mesh: the visible surface from depth")
    ap.add_argument("--no-unmodeled", action="store_true", help="do not show table-top things the world has no body for")
    ap.add_argument("--remove", action="store_true", help="undo: remove all photo textures")
    a = ap.parse_args(argv)
    from ..toollog import log_tool

    if a.remove:
        tree = ET.parse(a.world)
        strip(tree.getroot())
        tree.write(a.world)
        print(json.dumps({"removed": True}))
        return
    rep = apply(Path(a.world), Path(a.frames), not a.no_table, not a.no_backdrop, False if a.no_objects else a.objects,
                not a.no_unmodeled)
    log_tool("world.appearance", world=a.world, objects=len(rep["objects"]) + len(rep["meshes"]))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
