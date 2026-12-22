"""Success checker for the number-card button sequence task in the simulated world."""

import numpy as np

# Module-level state tracked across control steps
_STATE = {
    "last_step": -1,
    "is_down": {"left": False, "middle": False, "right": False},
    "events": [],
}

EXPECTED_EVENTS = ["left"] * 9 + ["right"] + ["middle"] + ["right"]
PRESS_THRESH = -0.0020    # button slide joint depressed by >= 2.0 mm
RELEASE_THRESH = -0.0008  # button slide joint released back above -0.8 mm


def _reset():
    _STATE["last_step"] = -1
    _STATE["is_down"] = {"left": False, "middle": False, "right": False}
    _STATE["events"] = []


def check(world) -> bool:
    """Called after every control step; returns True iff the full task contract is satisfied."""
    step_num = int(world.steps)
    if step_num <= _STATE["last_step"] and step_num <= 1:
        _reset()
    _STATE["last_step"] = step_num

    joint_map = {
        "left": "left_button_press",
        "middle": "middle_button_press",
        "right": "right_button_press",
    }

    for name, jname in joint_map.items():
        val = float(world.joint_q(jname))
        if not _STATE["is_down"][name]:
            if val <= PRESS_THRESH:
                _STATE["is_down"][name] = True
                _STATE["events"].append(name)
        else:
            if val >= RELEASE_THRESH:
                _STATE["is_down"][name] = False

    if _STATE["events"] != EXPECTED_EVENTS:
        return False

    # Also require all buttons currently released
    if any(_STATE["is_down"].values()):
        return False

    # Require both arms returned near their home start pose
    left_eef = np.asarray(world.tcp("left"), dtype=float)
    right_eef = np.asarray(world.tcp("right"), dtype=float)
    left_home = np.array([0.25374, -0.00945, 0.16891])
    right_home = np.array([0.25465, -0.60620, 0.15337])

    left_ok = float(np.linalg.norm(left_eef - left_home)) < 0.05 and left_eef[2] > 0.12
    right_ok = float(np.linalg.norm(right_eef - right_home)) < 0.05 and right_eef[2] > 0.12
    return bool(left_ok and right_ok)
