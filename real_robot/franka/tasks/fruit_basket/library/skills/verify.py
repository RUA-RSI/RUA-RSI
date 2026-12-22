"""Which toys does the side camera see in which basket / on the table."""
import numpy as np
from library.skills.scene import find_toys


def basket_report(robot, bowl_xy, colander_xy, bowl_r=0.15, colander_r=0.15, table_region=((0.45, 0.0), 0.45)):
    """Run find_toys on the right bowl, the colander and a wide table region (side image, no motion).
    Returns {'bowl': [names], 'colander': [names], 'table': [names seen outside both baskets], 'detail': {...}}.
    Toy names: banana, corn, orange, mango, eggplant, cabbage. The arm can hide toys: run it with the arm at home.
    Fails if: colours misclassified (look at the side image yourself: this is a hint, not the truth); the arm/gripper
    covers a basket (park first)."""
    b = find_toys(robot, bowl_xy, bowl_r, z=0.04)["toys"]
    c = find_toys(robot, colander_xy, colander_r, z=0.04)["toys"]
    t = find_toys(robot, table_region[0], table_region[1], z=0.03)["toys"]
    table = []
    for k, e in t.items():   # in the image: outside both baskets' outlines (rim circle at 0.10 m, floor at 0)
        if not (_in_outline(robot, e["pixel"], bowl_xy, bowl_r) or _in_outline(robot, e["pixel"], colander_xy, colander_r)):
            table.append(k)
    return {"bowl": sorted(b), "colander": sorted(c), "table": sorted(table),
            "detail": {"bowl": {k: v["pixel"] for k, v in b.items()}, "colander": {k: v["pixel"] for k, v in c.items()}}}


def _in_outline(robot, uv, c, r, rim_z=0.10, margin=0.01):
    """True if pixel uv lies inside the side-image silhouette of a basket (convex hull of its rim circle at rim_z and
    its floor circle at 0), i.e. a toy seen there is in/on the basket, not on the table."""
    pts = []
    for z in (0.0, rim_z):
        for a in np.linspace(0, 2 * np.pi, 36, endpoint=False):
            u, v, _ = robot.world_to_pixel("side", [c[0] + (r + margin) * np.cos(a), c[1] + (r + margin) * np.sin(a), z])
            pts.append((u, v))
    P = np.array(pts)
    cu, cv = P.mean(axis=0)
    ang = np.arctan2(P[:, 1] - cv, P[:, 0] - cu)
    a0 = np.arctan2(uv[1] - cv, uv[0] - cu)
    d = np.hypot(uv[0] - cu, uv[1] - cv)
    near = np.abs((ang - a0 + np.pi) % (2 * np.pi) - np.pi) < 0.2
    return bool(d <= np.hypot(P[near, 0] - cu, P[near, 1] - cv).max())
