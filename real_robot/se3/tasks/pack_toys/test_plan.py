"""Dry run of harness.md phases, in order (same scripts, same parameters). Each ph(...) = one harness phase."""
import math
from library.skills.task import measure_object, pick_object, turn_front_to, place_object
from library.skills.motion import home, carry_to, move, turn_with_regrasp, wrap

UP = math.pi / 2
LOG = []


def ph(name, r):
    LOG.append((name, r))
    keep = {k: v for k, v in r.items() if k not in ("moves",)} if isinstance(r, dict) else r
    print("PHASE", name, keep)
    return r


def use(meas, prior_c, prior_a, tol=0.06):
    """Take a measurement if it is plausible (within tol of the prior and front within 35 deg), else the prior."""
    if meas.get("ok"):
        c = meas["center_xy"]
        da = abs((meas["front_angle"] - prior_a + math.pi) % (2 * math.pi) - math.pi)
        if math.hypot(c[0] - prior_c[0], c[1] - prior_c[1]) < tol and da < 0.6:
            return c, meas["front_angle"], meas
    return prior_c, prior_a, None


def run(robot):
    # P1 shoe (right arm): pinch the heel's back wall, closing along the shoe axis
    S_C, S_A, S_L = [0.42, -0.555], math.radians(7), 0.26
    m = ph("P1a measure shoe", measure_object(robot, "right", S_C, "red", 0.05, S_A, back=0.05, view_z=0.26))
    sc, sa, mm = use(m, S_C, S_A)
    L = S_L  # measured blob length is unreliable (shaded parts); keep the prior length
    off = -(L / 2 - 0.008)
    ph("P1b pick shoe", pick_object(robot, "right", sc, sa, off, 0.035, lift_z=0.25, along=True))
    ph("P1c turn shoe", turn_with_regrasp(robot, "right", wrap(UP - sa), 0.045, 0.035, lift_z=0.25))
    ph("P1d place shoe", place_object(robot, "right", [0.415, -0.27], off, 0.14, carry_z=0.26))
    # P2 toothbrush (right arm)
    T_C, T_A = [0.386, -0.758], math.radians(-19)
    m = ph("P2a measure toothbrush", measure_object(robot, "right", T_C, "lightblue", 0.012, T_A, back=0.05, view_z=0.24))
    tc, ta, _ = use(m, T_C, T_A)
    ph("P2b pick toothbrush", pick_object(robot, "right", tc, ta, 0.0, 0.012, lift_z=0.24))
    ph("P2c turn toothbrush", turn_with_regrasp(robot, "right", wrap(UP - ta), 0.02, 0.012, lift_z=0.24))
    ph("P2d place toothbrush", place_object(robot, "right", [0.50, -0.31], 0.0, 0.13, carry_z=0.25))
    # P3 hammer: right arm grasps the handle next to the head (centre of mass), low carry around the box,
    # sets it down on the table along +y, left arm picks it there and puts it in the box
    H_C, H_A = [0.5245, -0.72], math.radians(53.8)
    m = ph("P3a measure hammer", measure_object(robot, "right", H_C, "dark", 0.02, H_A, back=0.05, view_z=0.26))
    hc, ha, _ = use(m, H_C, H_A)
    ph("P3b pick hammer (right)", pick_object(robot, "right", hc, ha, 0.10, 0.016, lift_z=0.06))
    ph("P3c carry to handover", carry_to(robot, "right", [0.20, -0.40], 0.06, via=[[0.32, -0.62]]))
    ph("P3d turn hammer", turn_front_to(robot, "right", ha, UP))
    ph("P3e set hammer down", place_object(robot, "right", [0.20, -0.50], 0.10, 0.03, carry_z=0.06, retreat_z=0.15))
    robot.go_home(arm="right", max_steps=80)
    m = ph("P3f re-measure hammer", measure_object(robot, "left", [0.20, -0.50], "dark", 0.02, UP, back=0.05, view_z=0.26))
    hc2, ha2, _ = use(m, [0.20, -0.50], UP)
    ph("P3g pick hammer (left)", pick_object(robot, "left", hc2, ha2, 0.10, 0.016, lift_z=0.18))
    ph("P3h turn hammer", turn_front_to(robot, "left", ha2, UP))
    ph("P3i place hammer", place_object(robot, "left", [0.47, -0.255], 0.10, 0.12, carry_z=0.18))
    # P4 car (left arm)
    C_C, C_A = [0.355, 0.04], 0.0
    m = ph("P4a measure car", measure_object(robot, "left", C_C, "orange", 0.035, C_A, back=0.05, view_z=0.24))
    cc, ca, _ = use(m, C_C, C_A)
    ph("P4b pick car", pick_object(robot, "left", cc, ca, 0.0, 0.015, lift_z=0.24))
    ph("P4c turn car", turn_with_regrasp(robot, "left", wrap(UP - ca), 0.025, 0.015, lift_z=0.24))
    ph("P4d place car", place_object(robot, "left", [0.40, -0.20], 0.0, 0.17, carry_z=0.25))
    # P5 finish
    ph("P5 home", home(robot, "both"))
    print("steps_used", robot.state()["steps_used"])
