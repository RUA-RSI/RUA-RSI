"""Object tools for building a world: find objects in the frames, and add physically sensible objects.

    ./py -m rua_rsi.world.objects segment                 # list objects above the table (from depth) + segments.png
    ./py -m rua_rsi.world.objects auto --out world.xml    # starter world with one simple body per segment
    ./py -m rua_rsi.world.objects add bowl --world world.xml --name black_bowl --pos 0.13 -0.07 --radius 0.055 --height 0.05
    ./py -m rua_rsi.world.objects kinds                   # every kind and its parameters

segment: points more than 6 mm above the table plane (agentview depth) are grouped into connected blobs on a 5 mm
grid; points around the gripper and blobs taller than 32 cm (the robot) or thin edge strips are dropped. For each blob: pixel box and centre, world centre, footprint (length, width, yaw), height, median colour and
a shape guess (round / box). segments.png shows the numbered blobs on the photo; segments.json has the numbers.
Blobs that touch or stack (a bowl on a plate) can merge; split them by hand.

add: kinds and what they are for
  box, cylinder            solid objects (cartons, cans, bottles as a first approximation)
  bowl, plate, mug         containers you can put things in: a bottom plus a ring of wall pieces (hollow, unlike a
                           cylinder); a mug has a handle
  bottle                   body + narrower neck (two cylinders)
  basket, tray             open box: bottom and four walls
  cabinet                  fixed cabinet with N drawers that slide out (joint per drawer, handles)
  microwave                fixed box with a hinged door (joint "<name>_door") and a cavity
  knob                     a turnable knob on a fixed base (stove switches; joint "<name>_knob")
Positions are world-frame metres; `--pos x y` puts the object's bottom on the table (z from the table top), or give
`--pos x y z` for the bottom height. `--yaw` rotates about z. Colours: `--rgba r g b a` or `--color-from-pixel u v`
(median colour around that agentview pixel). Free objects get a free joint; cabinet, microwave and knob are fixed.
Run `./py -m rua_rsi.world.appearance --world world.xml` afterwards to texture the objects with the photo.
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

KINDS: dict[str, dict[str, float]] = {
    "box": {"length": 0.06, "width": 0.04, "height": 0.08, "mass": 0.2},
    "cylinder": {"radius": 0.03, "height": 0.1, "mass": 0.2},
    "bowl": {"radius": 0.06, "height": 0.05, "base_radius": 0.035, "wall": 0.006, "mass": 0.15, "pieces": 16},
    "plate": {"radius": 0.09, "height": 0.02, "base_radius": 0.07, "wall": 0.005, "mass": 0.2, "pieces": 20},
    "mug": {"radius": 0.04, "height": 0.09, "wall": 0.006, "mass": 0.15, "pieces": 14, "handle": 1.0},
    "bottle": {"radius": 0.035, "height": 0.25, "neck_radius": 0.013, "neck_height": 0.07, "mass": 0.4},
    "basket": {"length": 0.16, "width": 0.14, "height": 0.08, "wall": 0.005, "mass": 0.3},
    "tray": {"length": 0.2, "width": 0.14, "height": 0.02, "wall": 0.005, "mass": 0.2},
    "cabinet": {"length": 0.2, "width": 0.3, "height": 0.25, "drawers": 2, "wall": 0.008, "travel": 0.15},
    "microwave": {"length": 0.25, "width": 0.35, "height": 0.2, "wall": 0.01, "door_side": 1.0},
    "knob": {"radius": 0.015, "height": 0.02, "base": 0.03, "range_deg": 90.0},
}


# -------------------------------------------------------------------------------------------------- utils
def _f(v: Any) -> str:
    return " ".join(f"{float(x):.4f}" for x in (v if hasattr(v, "__len__") else [v]))


def _table(frames: Path) -> tuple[dict[str, Any], np.ndarray, float]:
    from .init import estimate_table

    calib = json.loads((frames / "agentview_t0_calib.json").read_text())
    depth = np.load(frames / "agentview_t0_depth.npy")
    return calib, depth, estimate_table(calib, depth)["top_z"]


def _rgb(frames: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(frames / "agentview_t0.png").convert("RGB"))


def color_at(frames: Path, u: float, v: float, r: int = 4) -> list[float]:
    im = _rgb(frames)
    patch = im[max(0, int(v) - r): int(v) + r + 1, max(0, int(u) - r): int(u) + r + 1].reshape(-1, 3)
    return [round(float(x) / 255, 3) for x in np.median(patch, axis=0)] + [1.0]


# ------------------------------------------------------------------------------------------------ segment
def segment(frames: Path, min_height: float = 0.006, cell: float = 0.005, min_cells: int = 6,
            return_labels: bool = False) -> Any:
    """Objects standing on the table, from the agentview depth. With return_labels, also an (H, W) image of segment
    ids (0 = none)."""
    from scipy import ndimage

    calib, depth, top = _table(frames)
    h, w = depth.shape
    pts = point_cloud(calib, depth, stride=1).reshape(h, w, 3)
    above = (pts[..., 2] > top + min_height) & (pts[..., 2] < top + 0.6) & np.isfinite(pts[..., 2])
    # keep only points over the table's footprint (not the robot base, walls, floor)
    on = np.abs(pts[..., 2] - top) < 0.006
    if on.sum() > 50:
        lo, hi = np.percentile(pts[on][:, :2], 1, axis=0) - 0.02, np.percentile(pts[on][:, :2], 99, axis=0) + 0.02
        above &= (pts[..., 0] > lo[0]) & (pts[..., 0] < hi[0]) & (pts[..., 1] > lo[1]) & (pts[..., 1] < hi[1])
    # not the robot: drop points around the gripper (from the recorded state), and later blobs taller than an object
    st_p = frames / "state_t0.json"
    if st_p.exists():
        eef = np.asarray(json.loads(st_p.read_text())["eef_pos"], dtype=float)
        near = (np.hypot(pts[..., 0] - eef[0], pts[..., 1] - eef[1]) < 0.11) & (pts[..., 2] > eef[2] - 0.08)
        above &= ~near
    vs, us = np.nonzero(above)
    P = pts[vs, us]
    labels = np.zeros((h, w), dtype=int)
    if len(P) == 0:
        return ([], labels) if return_labels else []
    gx = np.floor((P[:, 0] - P[:, 0].min()) / cell).astype(int)
    gy = np.floor((P[:, 1] - P[:, 1].min()) / cell).astype(int)
    occ = np.zeros((gx.max() + 1, gy.max() + 1), dtype=bool)
    occ[gx, gy] = True
    lab, n = ndimage.label(ndimage.binary_closing(occ, iterations=1))
    rgb = _rgb(frames)
    out = []
    for k in range(1, n + 1):
        sel = lab[gx, gy] == k
        if (lab == k).sum() < min_cells or sel.sum() < 30:
            continue
        p, uu, vv = P[sel], us[sel], vs[sel]
        xy = p[:, :2]
        c = xy.mean(0)
        ev, evec = np.linalg.eigh(np.cov((xy - c).T) + 1e-9 * np.eye(2))
        major = evec[:, 1]
        yaw = math.atan2(major[1], major[0])
        rot = np.array([[math.cos(-yaw), -math.sin(-yaw)], [math.sin(-yaw), math.cos(-yaw)]])
        loc = (xy - c) @ rot.T
        length, width = float(np.ptp(loc[:, 0])), float(np.ptp(loc[:, 1]))
        mid = (loc.max(0) + loc.min(0)) / 2
        center = c + mid @ rot  # box centre (not the point mean, which leans toward the camera)
        height = float(np.percentile(p[:, 2], 98) - top)
        if height > 0.32 or (max(length, width) > 5 * max(min(length, width), 1e-3) and height < 0.03):
            continue  # robot arm / base, or a thin strip along a table edge
        # round if the footprint fills an ellipse rather than its rectangle
        cells = (lab == k).sum() * cell * cell
        fill = cells / max(length * width, 1e-6)
        shape = "round" if 0.6 < fill < 0.86 and min(length, width) / max(length, width, 1e-6) > 0.7 else "box"
        col = np.median(rgb[vv, uu], axis=0) / 255
        labels[vv, uu] = k + 100000  # renumbered below
        out.append({"_k": k, "id": len(out) + 1, "pixel_box": [int(uu.min()), int(vv.min()), int(uu.max()), int(vv.max())],
                    "pixel_center": [int(np.median(uu)), int(np.median(vv))],
                    "xyz_center": [round(float(center[0]), 4), round(float(center[1]), 4), round(top + height / 2, 4)],
                    "footprint_m": [round(length, 4), round(width, 4)], "yaw_rad": round(yaw, 3), "height_m": round(height, 4),
                    "shape_guess": shape, "rgba": [round(float(x), 3) for x in col] + [1.0], "n_points": int(sel.sum())})
    out.sort(key=lambda s: -s["n_points"])
    final = np.zeros_like(labels)
    for i, s in enumerate(out, 1):
        s["id"] = i
        final[labels == s.pop("_k") + 100000] = i
    return (out, final) if return_labels else out


def segment_image(frames: Path, segs: list[dict[str, Any]], path: Path) -> None:
    from PIL import Image, ImageDraw

    im = Image.fromarray(_rgb(frames))
    d = ImageDraw.Draw(im)
    for s in segs:
        x0, y0, x1, y1 = s["pixel_box"]
        d.rectangle([x0, y0, x1, y1], outline=(255, 40, 40), width=2)
        d.text((x0 + 2, max(0, y0 - 12)), str(s["id"]), fill=(255, 255, 0))
    im.save(path)


# ------------------------------------------------------------------------------------------------ builders
def _geom(parent: ET.Element, **a: Any) -> ET.Element:
    return ET.SubElement(parent, "geom", {k: (v if isinstance(v, str) else _f(v)) for k, v in a.items()})


def _ring(body: ET.Element, n: int, r_in: float, r_out: float, h: float, z0: float, wall: float, rgba: str, mass: float) -> None:
    """n wall pieces around the z axis from radius r_in (bottom) to r_out (top), height h starting at z0."""
    slant = math.hypot(r_out - r_in, h)
    tilt = math.atan2(r_out - r_in, h)
    half_w = (r_in + r_out) / 2 * math.pi / n * 1.15
    for i in range(n):
        th = 2 * math.pi * i / n
        rc = (r_in + r_out) / 2 + wall / 2
        pos = [rc * math.cos(th), rc * math.sin(th), z0 + h / 2]
        # rotate about z by th, then tilt outward about the local y axis
        qz = [math.cos(th / 2), 0, 0, math.sin(th / 2)]
        qy = [math.cos(tilt / 2), 0, math.sin(tilt / 2), 0]
        q = _qmul(qz, qy)
        _geom(body, type="box", size=[wall / 2, half_w, slant / 2], pos=pos, quat=q, rgba=rgba, mass=mass / n)


def _qmul(a: list[float], b: list[float]) -> list[float]:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def build(kind: str, name: str, pos: list[float], yaw: float, rgba: list[float], p: dict[str, float]) -> ET.Element:
    """MJCF body for one object; pos = (x, y, z of its bottom)."""
    col = _f(rgba)
    q = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    body = ET.Element("body", name=name, pos=_f(pos), quat=_f(q))
    free = kind not in ("cabinet", "microwave", "knob")
    if free:
        ET.SubElement(body, "freejoint", name=f"{name}_free")
    if kind == "box":
        _geom(body, type="box", size=[p["length"] / 2, p["width"] / 2, p["height"] / 2], pos=[0, 0, p["height"] / 2], rgba=col, mass=p["mass"])
    elif kind == "cylinder":
        _geom(body, type="cylinder", size=[p["radius"], p["height"] / 2], pos=[0, 0, p["height"] / 2], rgba=col, mass=p["mass"])
    elif kind in ("bowl", "plate"):
        t = p["wall"]
        _geom(body, type="cylinder", size=[p["base_radius"], t / 2], pos=[0, 0, t / 2], rgba=col, mass=p["mass"] * 0.4)
        _ring(body, int(p["pieces"]), p["base_radius"], p["radius"], p["height"] - t, t, t, col, p["mass"] * 0.6)
    elif kind == "mug":
        t = p["wall"]
        _geom(body, type="cylinder", size=[p["radius"], t / 2], pos=[0, 0, t / 2], rgba=col, mass=p["mass"] * 0.3)
        _ring(body, int(p["pieces"]), p["radius"] - t, p["radius"] - t, p["height"] - t, t, t, col, p["mass"] * 0.6)
        if p.get("handle", 1.0):
            hz = p["height"] * 0.55
            _geom(body, type="capsule", fromto=[p["radius"], 0, hz + 0.025, p["radius"] + 0.025, 0, hz + 0.02], size=[0.006], rgba=col, mass=0.01)
            _geom(body, type="capsule", fromto=[p["radius"] + 0.025, 0, hz + 0.02, p["radius"] + 0.025, 0, hz - 0.02], size=[0.006], rgba=col, mass=0.01)
            _geom(body, type="capsule", fromto=[p["radius"] + 0.025, 0, hz - 0.02, p["radius"], 0, hz - 0.025], size=[0.006], rgba=col, mass=0.01)
    elif kind == "bottle":
        hb = p["height"] - p["neck_height"]
        _geom(body, type="cylinder", size=[p["radius"], hb / 2], pos=[0, 0, hb / 2], rgba=col, mass=p["mass"] * 0.9)
        _geom(body, type="cylinder", size=[p["neck_radius"], p["neck_height"] / 2], pos=[0, 0, hb + p["neck_height"] / 2], rgba=col, mass=p["mass"] * 0.1)
    elif kind in ("basket", "tray"):
        L, W, H, t = p["length"], p["width"], p["height"], p["wall"]
        _geom(body, type="box", size=[L / 2, W / 2, t / 2], pos=[0, 0, t / 2], rgba=col, mass=p["mass"] * 0.4)
        for sx in (-1, 1):
            _geom(body, type="box", size=[t / 2, W / 2, H / 2], pos=[sx * (L / 2 - t / 2), 0, H / 2], rgba=col, mass=p["mass"] * 0.15)
        for sy in (-1, 1):
            _geom(body, type="box", size=[L / 2, t / 2, H / 2], pos=[0, sy * (W / 2 - t / 2), H / 2], rgba=col, mass=p["mass"] * 0.15)
    elif kind == "cabinet":
        L, W, H, t, n = p["length"], p["width"], p["height"], p["wall"], int(p["drawers"])
        # shell open at +x (the front); drawers slide out along +x
        _geom(body, type="box", size=[L / 2, W / 2, t / 2], pos=[0, 0, t / 2], rgba=col)
        _geom(body, type="box", size=[L / 2, W / 2, t / 2], pos=[0, 0, H - t / 2], rgba=col)
        _geom(body, type="box", size=[t / 2, W / 2, H / 2], pos=[-L / 2 + t / 2, 0, H / 2], rgba=col)
        for sy in (-1, 1):
            _geom(body, type="box", size=[L / 2, t / 2, H / 2], pos=[0, sy * (W / 2 - t / 2), H / 2], rgba=col)
        dh = (H - 2 * t) / n
        for i in range(n):
            zc = t + dh * (i + 0.5)
            d = ET.SubElement(body, "body", name=f"{name}_drawer{i + 1}", pos=_f([0, 0, zc]))
            ET.SubElement(d, "joint", name=f"{name}_drawer{i + 1}", type="slide", axis="1 0 0", range=_f([0, p["travel"]]), damping="5")
            iw, ih, il = W / 2 - t - 0.002, dh / 2 - 0.004, L / 2 - t
            _geom(d, type="box", size=[il, iw, t / 2], pos=[0, 0, -ih + t / 2], rgba=col, mass=0.1)
            _geom(d, type="box", size=[t / 2, iw, ih], pos=[L / 2 - t / 2, 0, 0], rgba=col, mass=0.05)       # front
            _geom(d, type="box", size=[t / 2, iw, ih * 0.7], pos=[-il + t / 2, 0, -ih * 0.3], rgba=col, mass=0.03)  # back
            for sy in (-1, 1):
                _geom(d, type="box", size=[il, t / 2, ih * 0.7], pos=[0, sy * (iw - t / 2), -ih * 0.3], rgba=col, mass=0.03)
            _geom(d, type="capsule", fromto=[L / 2 + 0.02, -0.04, 0, L / 2 + 0.02, 0.04, 0], size=[0.006], rgba="0.6 0.6 0.6 1", mass=0.01)
            _geom(d, type="box", size=[0.01, 0.004, 0.004], pos=[L / 2 + 0.01, -0.04, 0], rgba="0.6 0.6 0.6 1", mass=0.005)
            _geom(d, type="box", size=[0.01, 0.004, 0.004], pos=[L / 2 + 0.01, 0.04, 0], rgba="0.6 0.6 0.6 1", mass=0.005)
    elif kind == "microwave":
        L, W, H, t = p["length"], p["width"], p["height"], p["wall"]
        for zc in (t / 2, H - t / 2):
            _geom(body, type="box", size=[L / 2, W / 2, t / 2], pos=[0, 0, zc], rgba=col)
        _geom(body, type="box", size=[t / 2, W / 2, H / 2], pos=[-L / 2 + t / 2, 0, H / 2], rgba=col)
        for sy in (-1, 1):
            _geom(body, type="box", size=[L / 2, t / 2, H / 2], pos=[0, sy * (W / 2 - t / 2), H / 2], rgba=col)
        side = 1.0 if p.get("door_side", 1.0) >= 0 else -1.0       # hinge on the +y (1) or -y (-1) edge of the front
        door = ET.SubElement(body, "body", name=f"{name}_door", pos=_f([L / 2, side * W / 2, H / 2]))
        ET.SubElement(door, "joint", name=f"{name}_door", type="hinge", axis="0 0 1",
                      range=_f([0, 1.9] if side > 0 else [-1.9, 0]), damping="0.5")
        _geom(door, type="box", size=[t / 2, W / 2, H / 2 - t], pos=[t / 2, -side * W / 2, 0], rgba=col, mass=0.3)
        _geom(door, type="capsule", fromto=[t + 0.02, -side * (W - 0.03), -0.05, t + 0.02, -side * (W - 0.03), 0.05],
              size=[0.007], rgba="0.6 0.6 0.6 1", mass=0.01)
    elif kind == "knob":
        _geom(body, type="cylinder", size=[p["base"], 0.003], pos=[0, 0, 0.003], rgba="0.2 0.2 0.2 1")
        k = ET.SubElement(body, "body", name=f"{name}_knob", pos=_f([0, 0, 0.006]))
        ET.SubElement(k, "joint", name=f"{name}_knob", type="hinge", axis="0 0 1", range=_f([0, math.radians(p["range_deg"])]), damping="0.02")
        _geom(k, type="cylinder", size=[p["radius"], p["height"] / 2], pos=[0, 0, p["height"] / 2], rgba=col, mass=0.02)
        _geom(k, type="box", size=[p["radius"] * 1.6, 0.004, p["height"] / 2], pos=[0, 0, p["height"] / 2], rgba=col, mass=0.01)
    else:
        raise ValueError(f"unknown kind {kind!r}; one of {sorted(KINDS)}")
    return body


def insert(world: Path, body: ET.Element) -> None:
    tree = ET.parse(world)
    wb = tree.getroot().find("worldbody")
    old = next((b for b in wb.findall("body") if b.get("name") == body.get("name")), None)
    if old is not None:
        wb.remove(old)
    wb.append(body)
    ET.indent(tree, space="  ")
    tree.write(world)


# -------------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.world.objects")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("segment", help="find objects above the table")
    s.add_argument("--frames", default="frames")
    s.add_argument("--image", default="segments.png")
    s.add_argument("--json", default="segments.json")
    au = sub.add_parser("auto", help="starter world with one simple body per segment")
    au.add_argument("--frames", default="frames")
    au.add_argument("--out", default="world.xml")
    sub.add_parser("kinds", help="kinds of objects and their parameters")
    ad = sub.add_parser("add", help="add an object to world.xml")
    ad.add_argument("kind", choices=sorted(KINDS))
    ad.add_argument("--world", default="world.xml")
    ad.add_argument("--frames", default="frames")
    ad.add_argument("--name", required=True)
    ad.add_argument("--pos", type=float, nargs="+", required=True, help="x y [z_bottom]")
    ad.add_argument("--yaw", type=float, default=0.0)
    ad.add_argument("--rgba", type=float, nargs=4)
    ad.add_argument("--color-from-pixel", type=float, nargs=2, metavar=("U", "V"))
    for k in sorted({k for v in KINDS.values() for k in v}):
        ad.add_argument(f"--{k.replace('_', '-')}", type=float, dest=k)
    a = ap.parse_args(argv)
    from ..toollog import log_tool

    if a.cmd == "kinds":
        print(json.dumps(KINDS, indent=1))
        return
    if a.cmd == "segment":
        segs = segment(Path(a.frames))
        segment_image(Path(a.frames), segs, Path(a.image))
        Path(a.json).write_text(json.dumps(segs, indent=1))
        log_tool("world.segment", n=len(segs))
        print(json.dumps({"n_segments": len(segs), "image": a.image, "segments": segs}, indent=1))
        return
    if a.cmd == "auto":
        from .init import build_world_xml

        frames = Path(a.frames)
        xml, meta = build_world_xml(frames)
        Path(a.out).write_text(xml)
        _, _, top = _table(frames)
        segs = segment(frames)
        names = []
        for sg in segs:
            name = f"obj{sg['id']}"
            L, W = sg["footprint_m"]
            H = max(sg["height_m"], 0.01)
            x, y, _ = sg["xyz_center"]
            if sg["shape_guess"] == "round":
                body = build("cylinder", name, [x, y, top], 0.0, sg["rgba"], {"radius": (L + W) / 4, "height": H, "mass": 0.2})
            else:
                body = build("box", name, [x, y, top], sg["yaw_rad"], sg["rgba"], {"length": L, "width": W, "height": H, "mass": 0.2})
            insert(Path(a.out), body)
            names.append({"name": name, **{k: sg[k] for k in ("pixel_center", "xyz_center", "footprint_m", "height_m", "shape_guess")}})
        segment_image(frames, segs, Path(a.out).parent / "segments.png")
        log_tool("world.auto", n=len(names))
        print(json.dumps({"wrote": a.out, "objects": names, "note": "rename objects and fix their shapes (containers, articulated parts)"}, indent=1))
        return
    p = dict(KINDS[a.kind])
    for k in p:
        if getattr(a, k, None) is not None:
            p[k] = getattr(a, k)
    frames = Path(a.frames)
    top = _table(frames)[2] if len(a.pos) == 2 else None
    pos = [a.pos[0], a.pos[1], a.pos[2] if len(a.pos) > 2 else top]
    rgba = list(a.rgba) if a.rgba else (color_at(frames, *a.color_from_pixel) if a.color_from_pixel else [0.6, 0.6, 0.6, 1.0])
    insert(Path(a.world), build(a.kind, a.name, pos, a.yaw, rgba, p))
    import mujoco

    mujoco.MjModel.from_xml_path(a.world)  # must compile
    log_tool("world.add", kind=a.kind, name=a.name)
    print(json.dumps({"added": a.name, "kind": a.kind, "pos": pos, "params": p}, indent=1))


if __name__ == "__main__":
    main()
