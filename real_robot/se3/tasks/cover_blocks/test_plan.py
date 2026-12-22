"""Dry run of harness.md phases, in order. Each block below = one phase script of the harness."""
import math
from library.skills.cups import measure_above, move_cup
from library.skills.perceive import locate, blob_near_pixel, block_seen
from library.skills.motion import move, home

H = 0.097          # cup height (top of the upside-down cup)
RT = 0.039         # cup top radius
TM = 0.45          # gripper lean for the middle (near reach limit)
BZ = 0.0125        # block centre height
EST = {"cup_left": [0.378, -0.002], "cup_middle": [0.395, -0.275], "cup_right": [0.352, -0.553],
       "dark_blue": [0.51, 0.01], "cyan": [0.515, -0.29], "green": [0.475, -0.57]}


TD_UV = {"dark_blue": (229, 206), "cyan": (306, 202), "green": (383, 205)}   # real topdown_t0 pixels
TD_R = 40      # px; 40 in this world (its topdown pose is the fitted estimate), 25 is enough on the real robot


def td(color, arm, P):
    r = block_seen(robot_ref[0], arm, color, P[color] + [BZ], td_uv=TD_UV[color], td_radius=TD_R)
    print("   CHECK", color, r)
    return r


robot_ref = [None]


def log(name, r):
    print("PHASE", name, {k: v for k, v in r.items() if k != "history"} if isinstance(r, dict) else r)


def run(robot):
    P = {}
    robot_ref[0] = robot
    # Phase 1: measure left cup + dark blue with the left arm
    r = measure_above(robot, "left", EST["cup_left"] + [H], "yellow", H, radius=200, r_top=RT); log("M_cup_left", r)
    P["cup_left"] = r["xyz"][:2]
    r = measure_above(robot, "left", EST["dark_blue"] + [BZ], "dark_blue", BZ); log("M_dark_blue", r)
    P["dark_blue"] = r["xyz"][:2]
    # Phase 2: cover dark blue with cup_left
    r = move_cup(robot, "left", P["cup_left"], P["dark_blue"], cup_h=H); log("C1", r); td("dark_blue", "left", P)
    # Phase 3: measure middle cup + cyan with the left arm
    r = measure_above(robot, "left", EST["cup_middle"] + [H], "yellow", H, radius=200, r_top=RT); log("M_cup_middle", r)
    P["cup_middle"] = r["xyz"][:2]
    r = measure_above(robot, "left", EST["cyan"] + [BZ], "cyan", BZ, tilt=TM); log("M_cyan", r)
    P["cyan"] = r["xyz"][:2]
    r = move_cup(robot, "left", P["cup_middle"], P["cyan"], cup_h=H, tilt=TM); log("C2", r); td("cyan", "left", P)
    home(robot, "left", max_steps=80)
    # right cup + green with right arm
    r = measure_above(robot, "right", EST["cup_right"] + [H], "yellow", H, radius=200, r_top=RT); log("M_cup_right", r)
    P["cup_right"] = r["xyz"][:2]
    r = measure_above(robot, "right", EST["green"] + [BZ], "green", BZ); log("M_green", r)
    P["green"] = r["xyz"][:2]
    r = move_cup(robot, "right", P["cup_right"], P["green"], cup_h=H); log("C3", r); td("green", "right", P)
    # uncover: green, dark blue, cyan
    r = measure_above(robot, "right", P["green"] + [H], "yellow", H, radius=200, r_top=RT, iters=1); log("M_U_green", r)
    r = move_cup(robot, "right", r["xyz"][:2], P["cup_right"], cup_h=H); log("U_green", r); td("green", "right", P)
    home(robot, "right", max_steps=80)
    r = measure_above(robot, "left", P["dark_blue"] + [H], "yellow", H, radius=200, r_top=RT, iters=1); log("M_U_dark_blue", r)
    r = move_cup(robot, "left", r["xyz"][:2], P["cup_left"], cup_h=H); log("U_dark_blue", r); td("dark_blue", "left", P)
    r = measure_above(robot, "left", P["cyan"] + [H], "yellow", H, radius=200, r_top=RT, iters=1, tilt=TM); log("M_U_cyan", r)
    r = move_cup(robot, "left", r["xyz"][:2], P["cup_middle"], cup_h=H, tilt=TM); log("U_cyan", r); td("cyan", "left", P)
    s = home(robot, "both"); print("END steps", s["steps_used"])
