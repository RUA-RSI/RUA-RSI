"""Dry run of harness.md phases (values = what phase M would measure; edit them on the real robot)."""
import math
from library.skills.motion import safe_move, go_home_checked, radial_angle, eef
from library.skills.perceive import look_at, pixel_xyz, bright_blob
from library.skills.grasp import grasp_top
from library.skills.reorient import rotate_yaw_held, tilt_held
from library.skills.insert import press_down, insert_search, release_and_retreat
from library.skills.align import plan_alignment, turn_strip

ARM = "right"
C = [0.31, -0.405]            # charger centre (phase M1)
PHI = math.radians(150)       # prong direction (phase M1)
SEP = "across_fingers"        # blade layout (phase M1)
S = [0.4136, -0.364]          # target outlet centre (phase M2)
STRIP_AXIS = math.radians(97)  # strip long axis angle (phase M2)
SLOT_LINE = STRIP_AXIS        # line joining the two slots of the outlet (phase M2)
Z_TOP = 0.026
H = 0.027                     # charger cube size
L_PRONG = 0.016


def log(name, r):
    st = None
    print("PHASE", name, {k: v for k, v in r.items() if k not in ("moves", "tries")} if isinstance(r, dict) else r)


def run(robot):
    # M1/M2: look (values above stand for what was read in the images)
    log("M1", look_at(robot, [C[0], C[1], 0.013], arm=ARM, height=0.20, back=0.10))
    log("M1blob", bright_blob(robot, "wrist_" + ARM, 320, 200, radius=150, z=0.013))
    # A: turn the strip about the target outlet with the LEFT arm if needed
    pa = plan_alignment(ARM, S, SLOT_LINE, SEP); log("A-plan", pa)
    if abs(pa["delta"]) > 0.05:
        log("A", turn_strip(robot, ARM, S, STRIP_AXIS, pa["delta"]))
    # G: grasp charger
    back = 0.006
    Cg = [C[0] - back * math.cos(PHI), C[1] - back * math.sin(PHI)]
    g = grasp_top(robot, Cg, yaw=PHI + math.pi / 2, arm=ARM, grasp_z=0.013, approach_h=0.09, lift_z=0.12)
    log("G", g)
    # R: prongs towards the arm base, then tilt 90 deg above the outlet
    P = eef(robot, ARM)
    want = radial_angle(ARM, P) + math.pi
    d = (want - PHI + math.pi) % (2 * math.pi) - math.pi
    rr = rotate_yaw_held(robot, ARM, d); log("R-yaw", rr)
    a = radial_angle(ARM, S)
    yaw_t = a + math.pi / 2
    t = tilt_held(robot, ARM, [S[0], S[1], 0.13], yaw=yaw_t, tilt=1.57, n_inc=3); log("R-tilt", t)
    # I: insert
    z_full = Z_TOP + H / 2 + back
    z_contact = z_full + L_PRONG
    log("I-pre", safe_move(robot, [S[0], S[1], z_contact + 0.02], arm=ARM, yaw=yaw_t, tilt=1.57))
    ins = insert_search(robot, ARM, S, z_contact, z_full, yaw=yaw_t, tilt=1.57, step=0.003, rings=2)
    log("I", ins)
    # L: release, home
    log("L", release_and_retreat(robot, ARM, up=0.06, back=0.06, tilt=1.57))
    log("H", go_home_checked(robot, arm="both"))
    print("steps", robot.state()["steps_used"])
