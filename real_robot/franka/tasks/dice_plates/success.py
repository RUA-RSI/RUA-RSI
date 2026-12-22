"""Success in my world: the die rests flat on the table (not on a plate) with the face of N pips up (N = number of
plate_* bodies in the scene), gripper open, arm at the home posture. Die-local face normals (tools/make_scene.py):
+z 4, -z 3, +x 1, -x 6, +y 2, -y 5."""
import numpy as np

FACES = {(0, 0, 1): 4, (0, 0, -1): 3, (1, 0, 0): 1, (-1, 0, 0): 6, (0, 1, 0): 2, (0, -1, 0): 5}
HOME = np.array([0.3636, -0.008, 0.2875])   # tool point at the home posture (robot_state_t0.json)
_cfg = {}


def _qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def up_face(world):
    up_local = _qmat(world.body_quat("die")).T @ np.array([0, 0, 1.0])
    k = int(np.argmax(np.abs(up_local)))
    n = [0, 0, 0]; n[k] = int(np.sign(up_local[k]))
    return FACES[tuple(n)], float(abs(up_local[k]))


def check(world):
    if not _cfg:
        _cfg["plates"] = [b for b in world.body_names() if "plate_" in b]
        _cfg["n"] = len(_cfg["plates"])
    face, align = up_face(world)
    p = np.array(world.body_pos("die"))
    flat = align > 0.97 and 0.03 < p[2] < 0.05            # on the table; on a plate it would be z >= 0.053
    off_plates = all(np.hypot(*(p[:2] - np.array(world.body_pos(b))[:2])) > 0.1175 + 0.02 for b in _cfg["plates"])
    grip_open = world.gripper_opening() > 0.07
    home = np.linalg.norm(np.array(world.tcp()) - HOME) < 0.03
    return bool(face == _cfg["n"] and flat and off_plates and grip_open and home)
