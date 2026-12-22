"""Render an MJCF world's cameras photorealistically with Blender (Cycles, CPU). Runs in the Blender Python env (bpy +
mujoco); called by ``rua_rsi.sim.render``. Only RGB: depth and calibration come from MuJoCo (identical geometry).

    <blender env python> blender_rgb.py --world world.xml --qpos qpos.npy --out DIR --tag b0 --cameras agentview,wrist \
        --res 512 --light-seed 3 --samples 24
"""
import argparse
import math
import os
import sys

import bpy
import mujoco
import numpy as np


def mat4(R, p):
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = p
    return m


_IMAGES = {}


def tex_image(m, tid):
    """A MuJoCo texture as a Blender image (cached)."""
    if tid in _IMAGES:
        return _IMAGES[tid]
    w, h, c, adr = int(m.tex_width[tid]), int(m.tex_height[tid]), int(m.tex_nchannel[tid]), int(m.tex_adr[tid])
    data = np.asarray(m.tex_data[adr:adr + w * h * c], dtype=np.float32).reshape(h, w, c) / 255.0
    if c == 3:
        data = np.concatenate([data, np.ones((h, w, 1), np.float32)], axis=2)
    img = bpy.data.images.new(f"tex{tid}", width=w, height=h, alpha=True)
    img.pixels.foreach_set(np.flipud(data).ravel() if FLIP else data.ravel())
    img.pack()
    _IMAGES[tid] = img
    return img


FLIP = False
EMIS = 0.6


def add_mesh(name, verts, faces, M, rgba, rough, uvs=None, image=None, emission=0.0):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    me.update()
    if uvs is not None:
        layer = me.uv_layers.new(name="uv")
        for poly in me.polygons:
            for k, li in enumerate(poly.loop_indices):
                layer.data[li].uv = tuple(uvs[poly.index][k])
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    import mathutils
    ob.matrix_world = mathutils.Matrix(M.tolist())
    mat = bpy.data.materials.new(name + "_mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (float(rgba[0]), float(rgba[1]), float(rgba[2]), 1.0)
    if image is not None:
        tn = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tn.image = image
        mat.node_tree.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
        if emission > 0:  # photo textures carry the real light: part of them glows, the rest is lit by the random lights
            mat.node_tree.links.new(tn.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = float(emission)
    bsdf.inputs["Roughness"].default_value = rough
    if rgba[3] < 0.99:
        bsdf.inputs["Alpha"].default_value = float(rgba[3])
    me.materials.append(mat)
    for poly in me.polygons:
        poly.use_smooth = False
    return ob


def prim(gtype, size):
    """Vertices / faces of a MuJoCo primitive in its geom frame."""
    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        sx, sy, sz = size
        v = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
        f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return v, f
    if gtype in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        r, h, n = size[0], size[1], 32
        ring = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]
        v = [(x, y, -h) for x, y in ring] + [(x, y, h) for x, y in ring]
        f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
        if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:  # cylinder + flattened caps are enough for rendering
            v += [(0, 0, -h - r), (0, 0, h + r)]
        return np.array(v), f
    if gtype in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        rx = size[0]
        ry = size[1] if gtype == mujoco.mjtGeom.mjGEOM_ELLIPSOID else rx
        rz = size[2] if gtype == mujoco.mjtGeom.mjGEOM_ELLIPSOID else rx
        nu, nv = 24, 12
        v = [(rx * math.sin(math.pi * j / nv) * math.cos(2 * math.pi * i / nu), ry * math.sin(math.pi * j / nv) * math.sin(2 * math.pi * i / nu),
              rz * math.cos(math.pi * j / nv)) for j in range(nv + 1) for i in range(nu)]
        f = [(j * nu + i, j * nu + (i + 1) % nu, (j + 1) * nu + (i + 1) % nu, (j + 1) * nu + i) for j in range(nv) for i in range(nu)]
        return np.array(v), f
    if gtype == mujoco.mjtGeom.mjGEOM_PLANE:
        sx = size[0] if size[0] > 0 else 3.0
        sy = size[1] if size[1] > 0 else 3.0
        return np.array([[-sx, -sy, 0], [sx, -sy, 0], [sx, sy, 0], [-sx, sy, 0]]), [(0, 1, 2, 3)]
    return None, None


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--qpos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="b0")
    ap.add_argument("--cameras", default="agentview,wrist")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--light-seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    m = mujoco.MjModel.from_xml_path(a.world)
    d = mujoco.MjData(m)
    if a.qpos:
        d.qpos[:] = np.load(a.qpos)
    mujoco.mj_forward(m, d)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    sc.render.threads_mode = "FIXED"
    sc.render.threads = a.threads
    sc.render.resolution_x = sc.render.resolution_y = a.res
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"
    rng = np.random.default_rng(a.light_seed)
    global EMIS
    EMIS = float(rng.uniform(0.35, 0.75))
    for g in range(m.ngeom):
        if m.geom_group[g] == 3 or m.geom_group[g] > 4:  # as MuJoCo draws them: 3 = primitives replaced by photo meshes
            continue
        rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        if rgba[3] < 0.05:
            continue
        gt = m.geom_type[g]
        uvs = image = None
        if gt == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            v, f = m.mesh_vert[va:va + vn], m.mesh_face[fa:fa + fn]
            matid = m.geom_matid[g]
            tid = int(m.mat_texid[matid][1]) if matid >= 0 and np.ndim(m.mat_texid) == 2 else (int(m.mat_texid[matid]) if matid >= 0 else -1)
            ta = int(m.mesh_texcoordadr[mid]) if hasattr(m, "mesh_texcoordadr") else -1
            if tid >= 0 and ta >= 0 and m.mesh_texcoordnum[mid] > 0:
                tc = m.mesh_texcoord[ta:ta + m.mesh_texcoordnum[mid]]
                ftc = m.mesh_facetexcoord[fa:fa + fn]
                uvs = [[tc[i] for i in tri] for tri in ftc]
                image = tex_image(m, tid)
                rgba = np.array([1.0, 1.0, 1.0, rgba[3]])
        else:
            v, f = prim(gt, m.geom_size[g])
            if v is None:
                continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        emis = float(m.mat_emission[m.geom_matid[g]]) * EMIS if m.geom_matid[g] >= 0 and image is not None else 0.0
        add_mesh(name, v, f, mat4(d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]), rgba, float(rng.uniform(0.3, 0.8)), uvs, image, emis)
    # lighting: a sun from a random direction, an area light, a world colour, all from the light seed
    import mathutils
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = float(rng.uniform(0.5, 3.0))
    temp = rng.uniform(0.85, 1.0)
    sun.color = (1.0, float(temp), float(temp * rng.uniform(0.85, 1.0)))
    so = bpy.data.objects.new("sun", sun)
    so.rotation_euler = (float(rng.uniform(0.1, 0.9)), float(rng.uniform(-0.6, 0.6)), float(rng.uniform(0, 2 * math.pi)))
    sc.collection.objects.link(so)
    area = bpy.data.lights.new("area", "AREA")
    area.energy = float(rng.uniform(50, 300))
    area.size = 1.5
    ao = bpy.data.objects.new("area", area)
    ao.location = (float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1)), float(rng.uniform(2.0, 3.0)))
    sc.collection.objects.link(ao)
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    lv = float(rng.uniform(0.05, 0.4))
    bg.inputs["Color"].default_value = (lv, lv, lv * rng.uniform(0.9, 1.1), 1)
    sc.world = world
    os.makedirs(a.out, exist_ok=True)
    for cam in a.cameras.split(","):
        try:
            cid = m.camera(cam).id
        except KeyError:
            continue
        cd = bpy.data.cameras.new(cam)
        cd.sensor_fit = "VERTICAL"
        cd.angle_y = math.radians(float(m.cam_fovy[cid]))
        cd.clip_start = 0.01
        co = bpy.data.objects.new(cam, cd)
        sc.collection.objects.link(co)
        co.matrix_world = mathutils.Matrix(mat4(d.cam_xmat[cid].reshape(3, 3), d.cam_xpos[cid]).tolist())
        sc.camera = co
        sc.render.filepath = os.path.join(a.out, f"{cam}_{a.tag}.png")
        bpy.ops.render.render(write_still=True)
    print("rendered", a.out)


main()
