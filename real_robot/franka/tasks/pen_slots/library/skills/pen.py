"""Pick a loose pen, place it on a holder slot, push it in."""
import math
from library.skills.motion import wrap_yaw, safe_move


def pick_pen(robot, xy, grasp_yaw, z_grasp=0.012, approach_z=0.10, lift_z=0.15, min_open_m=0.004):
    """Grasp a pen lying on the table at its centre xy, fingers closing across it (grasp_yaw = pen axis +
    90 deg). Opens, moves above at approach_z, descends to z_grasp (tool point ~ pen centre height),
    closes, lifts to lift_z. Returns {"holding", "opening_m", "eef_pos", "descend": move result}.
    Fails: holding False (missed: fingers closed to < min_open_m) -> re-locate the pen (it may have rolled);
    'rejected'/'clamped_to_floor' in descend -> raise z_grasp by 3 mm."""
    robot.open_gripper()
    safe_move(robot, [xy[0], xy[1], approach_z], yaw=grasp_yaw, travel_z=approach_z)
    d = robot.move_to([xy[0], xy[1], z_grasp], yaw=grasp_yaw, max_steps=150)
    g = robot.close_gripper()
    st = robot.state()
    opening = st.get("gripper_opening_m", 0.0)
    # lift in short pieces: a fast long lift shakes the pen loose
    robot.move_to([xy[0], xy[1], lift_z], max_steps=300, segment_m=0.02)
    st2 = robot.state()
    holding = bool(g.get("holding_something", False)) and st2.get("gripper_opening_m", 0) > min_open_m
    return {"holding": holding, "opening_m": round(float(st2.get("gripper_opening_m", 0)), 4),
            "opening_at_close_m": round(float(opening), 4), "eef_pos": [round(v, 4) for v in st2["eef_pos"]],
            "descend": {k: d.get(k) for k in ("reached", "error_m", "rejected", "clamped_to_floor") if k in d}}


def place_pen_in_slot(robot, slot_xy, slot_axis=math.pi / 2, release_z=0.05, travel_z=0.15,
                      push_z=0.022, push_steps=60):
    """Carry the held pen above the slot (pen axis along slot_axis, i.e. fingers close across the slot),
    lower to release_z (tool point; the pen hangs ~1 cm below it), open, lift, close the empty gripper,
    push down with the closed fingertips to push_z at the slot centre, lift to travel_z.
    Returns {"release": move result, "push": move result (reached False = stopped on the pen: normal),
    "push_min_z": lowest tool z reached}.
    Fails: pen lands on a rib / neighbouring slot (check side image), push_z too low -> the station stops
    on contact; the push cannot move a pen sideways into the slot."""
    yaw = wrap_yaw(slot_axis + math.pi / 2)
    safe_move(robot, [slot_xy[0], slot_xy[1], travel_z], yaw=yaw, travel_z=travel_z, max_steps=600, segment_m=0.03)
    r = robot.move_to([slot_xy[0], slot_xy[1], release_z], yaw=yaw, max_steps=300, segment_m=0.02)
    robot.wait(3)
    robot.open_gripper()
    robot.move_to([slot_xy[0], slot_xy[1], release_z + 0.04], max_steps=100)
    robot.close_gripper()
    robot.move_to([slot_xy[0], slot_xy[1], push_z + 0.03], yaw=yaw, max_steps=100)
    p = robot.move_to([slot_xy[0], slot_xy[1], push_z], yaw=yaw, max_steps=push_steps)
    zmin = robot.state()["eef_pos"][2]
    robot.wait(3)
    robot.move_to([slot_xy[0], slot_xy[1], travel_z], max_steps=150)
    robot.open_gripper()
    return {"release": {k: r.get(k) for k in ("reached", "error_m", "rejected") if k in r},
            "push": {k: p.get(k) for k in ("reached", "error_m", "rejected", "clamped_to_floor") if k in p},
            "push_min_z": round(float(zmin), 4)}
