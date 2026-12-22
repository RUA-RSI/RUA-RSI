"""Button-pressing skills with bounded straight-line moves and per-press verification."""

import math
import numpy as np


def _bounded_steps(xyz_from, xyz_to, scale=2.0):
    dist = float(np.linalg.norm(np.asarray(xyz_to, dtype=float) - np.asarray(xyz_from, dtype=float)))
    return max(15, int(math.ceil(scale * (8.0 + 100.0 * dist))))


def press_button_times(
    robot,
    button_xyz,
    count=1,
    arm="left",
    hover_z=0.11,
    press_z=0.036,
    retract_z=0.082,
    final_z=0.14,
    yaw=1.57,
    tilt=0.26,
    hold_steps=3,
    close_first=True,
):
    """Press a button `count` times vertically from above using closed fingertips.

    The tool point (`eef_pos`) is between the fingertips, and the fingertips extend ~2 mm below `eef_pos`.
    For a button cap whose resting top surface is at `z ~ 0.048 - 0.056 m` and travels ~4-6 mm down,
    commanding `press_z = 0.036 m` drives the closed fingertips firmly through the button's full travel,
    while `retract_z = 0.082 m` lifts ~2.5-3.5 cm clear of the cap between consecutive presses so the
    button spring fully resets before the next press.

    Parameters
    ----------
    robot : Robot handle
        The station or world robot instance.
    button_xyz : sequence of 3 floats
        World `[x, y, z]` coordinates of the button cap centre (only `x` and `y` are used for horizontal
        targeting; heights are controlled by `hover_z`, `press_z`, `retract_z`, `final_z`).
    count : int
        Number of times to press the button (must be >= 1).
    arm : str
        `"left"` or `"right"`.
    hover_z : float
        Initial approach height (metres) directly above the button before the first press (default 0.11 m).
    press_z : float
        Target tool-point height (metres) at the bottom of each press stroke (default 0.036 m).
    retract_z : float
        Target tool-point height (metres) between consecutive presses so the button fully releases (default 0.082 m).
    final_z : float
        Safe height (metres) above the button after the final press completes (default 0.14 m).
    yaw : float or None
        Gripper yaw in radians (default 1.57 = pi/2).
    tilt : float or None
        Gripper tilt in radians (default 0.26).
    hold_steps : int
        Control steps to wait at the bottom of each press and at the top of each release (default 3).
    close_first : bool
        Whether to close the gripper before pressing (default True).

    Returns
    -------
    dict
        `{"ok": bool, "arm": str, "target_xy": [x, y], "requested_count": int,
          "completed_presses": int, "press_records": list[dict], "final_eef_pos": list[float],
          "steps_used_phase": int}`.
    """
    if int(count) < 1:
        raise ValueError(f"count must be >= 1, got {count}")

    bx = float(button_xyz[0])
    by = float(button_xyz[1])
    state_start = robot.state()
    steps_start = int(state_start["steps_used"])
    cur_eef = np.asarray(state_start[arm]["eef_pos"], dtype=float)

    # 1. Close the gripper first so the closed fingertips form a solid plunger
    if close_first:
        if state_start[arm]["gripper_opening"] > 0.015:
            robot.close_gripper(steps=12, arm=arm)
            cur_eef = np.asarray(robot.state()[arm]["eef_pos"], dtype=float)

    # 2. If the arm is currently low and far in xy, lift up first before moving horizontally
    xy_dist = float(np.linalg.norm(cur_eef[:2] - np.array([bx, by])))
    if xy_dist > 0.04 and cur_eef[2] < hover_z:
        safe_lift = [float(cur_eef[0]), float(cur_eef[1]), float(max(hover_z, 0.14))]
        robot.move_to(
            safe_lift,
            yaw=yaw,
            tilt=tilt,
            arm=arm,
            max_steps=_bounded_steps(cur_eef, safe_lift),
        )
        cur_eef = np.asarray(robot.state()[arm]["eef_pos"], dtype=float)

    # 3. Move to hover pose directly above the button centre
    hover_xyz = [bx, by, float(hover_z)]
    approach_res = robot.move_to(
        hover_xyz,
        yaw=yaw,
        tilt=tilt,
        arm=arm,
        max_steps=_bounded_steps(cur_eef, hover_xyz),
    )
    cur_eef = np.asarray(robot.state()[arm]["eef_pos"], dtype=float)

    press_records = []
    completed = 0
    n_presses = int(count)

    for i in range(n_presses):
        down_xyz = [bx, by, float(press_z)]
        down_steps = max(18, _bounded_steps(cur_eef, down_xyz))
        res_down = robot.move_to(
            down_xyz,
            yaw=yaw,
            tilt=tilt,
            arm=arm,
            max_steps=down_steps,
        )
        if hold_steps > 0:
            robot.wait(steps=int(hold_steps))
        bottom_state = robot.state()[arm]
        bottom_eef = [round(float(c), 5) for c in bottom_state["eef_pos"]]
        xy_err = float(np.linalg.norm(np.asarray(bottom_eef[:2]) - np.array([bx, by])))

        # Retract up so button releases completely
        up_z = float(final_z) if (i == n_presses - 1) else float(retract_z)
        up_xyz = [bx, by, up_z]
        up_steps = max(18, _bounded_steps(bottom_eef, up_xyz))
        res_up = robot.move_to(
            up_xyz,
            yaw=yaw,
            tilt=tilt,
            arm=arm,
            max_steps=up_steps,
        )
        if hold_steps > 0 and i < n_presses - 1:
            robot.wait(steps=int(hold_steps))
        top_state = robot.state()[arm]
        top_eef = [round(float(c), 5) for c in top_state["eef_pos"]]
        cur_eef = np.asarray(top_eef, dtype=float)

        # A press succeeded physically if the tool point descended below z = 0.052 m
        # within 2 cm of the button centre and rose back above z = 0.068 m.
        stroke_ok = (bottom_eef[2] <= 0.052) and (top_eef[2] >= 0.068) and (xy_err <= 0.020)
        if stroke_ok:
            completed += 1

        press_records.append(
            {
                "index": i + 1,
                "bottom_z": round(bottom_eef[2], 4),
                "top_z": round(top_eef[2], 4),
                "xy_error_m": round(xy_err, 4),
                "down_planned": bool(res_down.get("planned", True)),
                "up_planned": bool(res_up.get("planned", True)),
                "stroke_ok": bool(stroke_ok),
            }
        )

    state_end = robot.state()
    final_eef = [round(float(c), 5) for c in state_end[arm]["eef_pos"]]
    return {
        "ok": completed == n_presses,
        "arm": arm,
        "target_xy": [round(bx, 5), round(by, 5)],
        "requested_count": n_presses,
        "completed_presses": completed,
        "approach_planned": bool(approach_res.get("planned", True)),
        "press_records": press_records,
        "final_eef_pos": final_eef,
        "steps_used_phase": int(state_end["steps_used"]) - steps_start,
    }


def return_arms_home(robot, arm="both", safe_lift_z=0.15):
    """Safely lift any low arm(s) clear of the table/buttons and return to the folded start pose.

    Parameters
    ----------
    robot : Robot handle
        The station or world robot instance.
    arm : str
        `"left"`, `"right"`, or `"both"` (default `"both"`).
    safe_lift_z : float
        Minimum z height (metres) before invoking joint-space `go_home` (default 0.15 m).

    Returns
    -------
    dict
        `{"ok": bool, "left_eef": list[float], "right_eef": list[float], "steps_used_phase": int}`.
    """
    st0 = robot.state()
    steps0 = int(st0["steps_used"])
    arms_to_check = ["left", "right"] if arm == "both" else [arm]
    for a in arms_to_check:
        eef = np.asarray(st0[a]["eef_pos"], dtype=float)
        if eef[2] < safe_lift_z:
            up = [float(eef[0]), float(eef[1]), float(safe_lift_z)]
            robot.move_to(up, arm=a, max_steps=_bounded_steps(eef, up))

    robot.go_home(arm=arm, max_steps=120)
    robot.open_gripper(steps=10, arm=arm)
    robot.wait(steps=5)
    st1 = robot.state()
    left_eef = [round(float(c), 5) for c in st1["left"]["eef_pos"]]
    right_eef = [round(float(c), 5) for c in st1["right"]["eef_pos"]]
    # Check both arms are near start pose (x ~ 0.25, z > 0.12)
    left_ok = (0.18 <= left_eef[0] <= 0.31) and (left_eef[2] >= 0.12)
    right_ok = (0.18 <= right_eef[0] <= 0.31) and (right_eef[2] >= 0.12)
    return {
        "ok": bool(left_ok and right_ok),
        "left_eef": left_eef,
        "right_eef": right_eef,
        "steps_used_phase": int(st1["steps_used"]) - steps0,
    }
