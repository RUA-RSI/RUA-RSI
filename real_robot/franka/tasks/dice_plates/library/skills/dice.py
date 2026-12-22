"""Decide which way to roll the die next, from the current top face, the plate count and the last roll."""
import math


def choose_roll(top, n, options, last_dir_rad=None, die_size=0.08):
    """Pick the next roll. top: pips on the top face now; n: the plate count (target); options: tip_plan() output
    (4 face-normal directions with "ok", "dir_rad", "landing_xy", "ok2" if available); last_dir_rad: direction of the
    previous roll, or None.
    Rule (opposite faces add up to 7; rolling toward dir brings the face looking toward -dir to the top):
      top == n          -> {"done": True}
      top == 7 - n      -> roll twice in the SAME direction (prefer one whose 2nd landing is clear too: "ok2").
      after a roll along an axis, if top is neither n nor 7-n -> n is on the OTHER axis: roll perpendicular to it.
      otherwise         -> any ok direction (n is on a side face; the next top tells which).
    Returns {"done", "dir_rad", "repeat" (how many rolls in that direction), "why", "candidates"} or
    {"done": False, "dir_rad": None, "why": ...} if no safe direction (then move the die off the plates first
    or pass custom stacks)."""
    if top == n:
        return {"done": True, "why": "top already shows n"}
    ok = [o for o in options if o["ok"]]
    if top == 7 - n:
        both = [o for o in ok if o.get("ok2", True)]
        cand = both or ok
        if not cand:
            return {"done": False, "dir_rad": None, "why": "no safe direction"}
        return {"done": False, "dir_rad": cand[0]["dir_rad"], "repeat": 2 if both else 1,
                "why": "n is underneath: two rolls the same way" + ("" if both else " (2nd landing not clear: re-plan after 1st)"),
                "candidates": [o["dir_rad"] for o in cand]}
    cand = ok
    why = "n is on a side face: any direction"
    if last_dir_rad is not None:
        perp = [o for o in ok if abs(math.cos(o["dir_rad"] - last_dir_rad)) < 0.5]
        if perp:
            cand = perp
            why = "n is on the axis perpendicular to the last roll"
        else:
            why = "perpendicular directions blocked; rolling along the old axis (does not progress unless it moves the die to room)"
    if not cand:
        return {"done": False, "dir_rad": None, "why": "no safe direction"}
    return {"done": False, "dir_rad": cand[0]["dir_rad"], "repeat": 1, "why": why, "candidates": [o["dir_rad"] for o in cand]}
