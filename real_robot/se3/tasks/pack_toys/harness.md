# Harness: 4 objects into the box, fronts pointing left (+y), then home

Read this first; then run the phases in order, one script per phase, and look at the cameras after each.
Skills: `library/skills/motion.py` (move, view_point, pick, rotate_held, turn_with_regrasp, place, carry_to,
ensure_yaw, home), `task.py` (measure_object, pick_object, turn_front_to, place_object), `perceive.py`
(color_mask, measure_blob, pixel_world, in_view). Every script starts with
```python
import math
from library.skills.task import measure_object, pick_object, turn_front_to, place_object
from library.skills.motion import home, carry_to, move, turn_with_regrasp, wrap, view_point
UP = math.pi / 2
```
`test_plan.py` is the dry run of exactly these phases.

## 1. Scene and goal
World frame: x away from the arms, y left, z up, table z = 0. Left base (0,0), right base (0,-0.61).
"front angle" = world direction of an object's front end (0 = +x, pi/2 = +y). Goal front angle for all = pi/2.

| object | topdown_t0 px | look | estimate (wrist t0) | front now | confidence |
|---|---|---|---|---|---|
| toy car | (213,245) | orange sports car 12x5x3.5 cm | centre (0.355, 0.040) | nose/windshield at +x, angle ~0 | +-1.5 cm |
| red shoe | (385,235) | red knit sneaker ~26x9x7 cm, heel collar + white-dot tab at the arm end | centre (0.42,-0.555); heel end ~(0.29,-0.56) | toe at +x, ~+7 deg | +-2 cm, length +-3 cm |
| toothbrush | (446,240) | light-blue manual toothbrush ~19 cm, 1.5 cm thick | centre (0.386,-0.758) | bristle head at +x, ~-19 deg | +-1.5 cm, angle +-10 deg |
| hammer | head (392,176), end (477,216) | claw hammer ~35 cm: grey steel head, red then black rubber handle, orange ring at end | head end (0.627,-0.58), handle end (0.422,-0.86); midpoint (0.525,-0.72) | head toward +x+y, ~54 deg | +-2 cm |
| box (target, DON'T MOVE) | outline (225,237)-(335,275)-(358,190)-(262,163) | open cardboard box, flaps up at far + right side | near-left top corner (0.397,-0.016,0.108); near-right ~(0.255,-0.367); rotated -22 deg; inside ~0.36 x 0.37, walls 0.105 high | - | +-1 cm near side, far side +-3 cm |

**Topdown calibration is biased**: pixel->world from topdown puts things ~5-9 cm too far in +x (car, hammer).
Use wrist cameras for every number. **Reach**: only the near ~0.16-0.2 m strip of the box is reachable
(left arm ~0.55-0.58 m from (0,0); right arm the same from (0,-0.61)); far half of the box is out of reach.

**Box layout (targets = object centres, all fronts +y)** — stacking is allowed (still "in the box"):
- shoe: centre (0.415, -0.27), toe at y ~ -0.14, heel ~ -0.40 (near row). RIGHT arm.
- toothbrush: centre (0.50, -0.31) (right of the hammer handle). RIGHT arm.
- hammer: centre (0.47, -0.255): head at y ~ -0.085, handle end ~ -0.43. LEFT arm (after handover).
- car: centre (0.40, -0.20) — lands on/next to the shoe toe; fine. LEFT arm.

Success contract: see `contract.md` (all 4 in the box footprint, low, front within ~35 deg of +y, box unmoved,
grippers open, both arms home).

## 2. Phases
Per phase: script, arm, steps (world), CHECK. After every phase also look at all 3 cameras.
General checks: `pick*` returns `held` (opening after lift > 4 mm), `yaw_err_before_descent` (< 0.1),
`blocked` (descent stopped on something). `turn_*` returns `error` (< 0.15 rad). `place*` returns
`opening_before_release` (> 4 mm means it was still holding the object when it opened).

### P0 look (0 steps)
`robot.observe()`; confirm the table matches section 1 (objects where listed). Note `steps_left`.

### P1 shoe — right arm (~350 steps)
P1a measure (re-measure in the wrist camera, ~60 steps):
```python
S_C, S_A, S_L = [0.42, -0.555], math.radians(7), 0.26
m = measure_object(robot, "right", S_C, "red", 0.05, S_A); print(m)
```
CHECK: `ok`, `center_xy` within ~6 cm of S_C, `front_angle` within ~35 deg of S_A. Look at wrist_right yourself:
find the heel end (collar opening, tab with white dots) in the image and get its world point with
`robot.pixel_to_plane("wrist_right", u, v, 0.05)`. Use the measured centre & angle if plausible; ALWAYS keep
S_L (blob length is unreliable). If you measured the heel end H directly: centre = H + (S_L/2)*(cos a, sin a).
P1b pick — pinch the heel's back wall (one finger inside the collar, one behind the heel; closing along the shoe):
```python
off = -(S_L/2 - 0.008)
r = pick_object(robot, "right", sc, sa, off, 0.035, lift_z=0.25, along=True); print(r)
```
CHECK: `held` True, `blocked` False; wrist_right/topdown: shoe hanging from the gripper by its heel, off the table.
P1c turn so the toe points +y:
```python
r = turn_with_regrasp(robot, "right", wrap(UP - sa), 0.045, 0.035, lift_z=0.25); print(r)
```
CHECK: `error` < 0.15 and `held`. In my world the first turn stopped at +0.64 of +1.52 rad (wrist limit) and the
skill re-grasped; if `held` False after that, the shoe is lying at its start spot turned by `turned_total`:
re-measure (P1a) and redo P1b/P1c with the new angle (~250 steps).
P1d place:
```python
r = place_object(robot, "right", [0.415, -0.27], off, 0.14, carry_z=0.26); print(r)
```
CHECK: `opening_before_release` > 0.004; topdown: red shoe inside the box near row, toe (narrow end) on the left.

### P2 toothbrush — right arm (~300 steps)
```python
T_C, T_A = [0.386, -0.758], math.radians(-19)
m = measure_object(robot, "right", T_C, "lightblue", 0.012, T_A); print(m)
```
CHECK `ok`, n_pixels > 300, length ~0.15-0.20; take `center_xy`, `front_angle` if within 6 cm / 35 deg.
Verify in the image which end has the bristles (should be the +x end): front_angle must point to it.
```python
r = pick_object(robot, "right", tc, ta, 0.0, 0.012, lift_z=0.24); print(r)
r = turn_with_regrasp(robot, "right", wrap(UP - ta), 0.02, 0.012, lift_z=0.24); print(r)
r = place_object(robot, "right", [0.50, -0.31], 0.0, 0.13, carry_z=0.25); print(r)
```
CHECK pick: `held`, `opening_closed` ~0.010-0.016 (toothbrush thickness). If `opening_closed` < 0.006 the
fingers closed beside it: re-measure from closer (view_z 0.20) and retry. Place: toothbrush in box, head left.
If (0.50,-0.31) is not reached (`reached` False, error > 2 cm), place at (0.46,-0.33) instead.

### P3 hammer — right arm then left arm via table handover (~550 steps)
The right arm cannot reach the left half of the box and the left arm cannot reach the hammer.
P3a measure (prior = midpoint of head end & handle end):
```python
H_C, H_A = [0.5245, -0.72], math.radians(53.8)
m = measure_object(robot, "right", H_C, "dark", 0.02, H_A); print(m)
```
"dark" also catches shadows/robot parts: trust it only if centre within 6 cm and angle within 35 deg; better,
click the head end and the handle end (orange ring) in wrist_right and use `robot.pixel_to_plane(...,0.015)`:
centre = midpoint, angle = atan2(head - end).
P3b grasp the handle right next to the head (near the centre of mass; offset +0.10 from the midpoint), low lift:
```python
r = pick_object(robot, "right", hc, ha, 0.10, 0.016, lift_z=0.06); print(r)
```
CHECK: `held`, `opening_closed` ~0.025-0.03 (handle). If it is >0.06 the fingers hit the head: offset 0.08.
P3c carry low around the box (outside its right wall), P3d turn head to +y, P3e set down on the table:
```python
r = carry_to(robot, "right", [0.20, -0.40], 0.06, via=[[0.32, -0.62]]); print(r)
r = turn_front_to(robot, "right", ha, UP); print(r)
r = place_object(robot, "right", [0.20, -0.50], 0.10, 0.03, carry_z=0.06, retreat_z=0.15); print(r)
robot.go_home(arm="right", max_steps=80)
```
CHECK after carry: `opening` > 0.004 (still holding). If 0: the hammer dropped on the way — it lies on the table
near the path; look in topdown, re-measure with the right arm and redo P3b-P3e from where it lies (~200 steps).
Never carry it over the box at z 0.06. After set-down: hammer on the table at x~0.20, along y, head at the
+y end (y ~ -0.34), clear of the box near-right corner (0.255,-0.367).
P3f re-measure with the left wrist camera, P3g pick (left), P3h trim the angle, P3i place:
```python
m = measure_object(robot, "left", [0.20, -0.50], "dark", 0.02, UP); print(m)   # or click head/end pixels
r = pick_object(robot, "left", hc2, ha2, 0.10, 0.016, lift_z=0.18); print(r)
r = turn_front_to(robot, "left", ha2, UP); print(r)
r = place_object(robot, "left", [0.47, -0.255], 0.10, 0.12, carry_z=0.18); print(r)
```
CHECK: held, then hammer in the box, head at the left end (y ~ -0.09), handle to the right, not on a wall.

### P4 car — left arm (~300 steps)
```python
C_C, C_A = [0.355, 0.04], 0.0
m = measure_object(robot, "left", C_C, "orange", 0.035, C_A); print(m)
r = pick_object(robot, "left", cc, ca, 0.0, 0.015, lift_z=0.24); print(r)
r = turn_with_regrasp(robot, "left", wrap(UP - ca), 0.025, 0.015, lift_z=0.24); print(r)
r = place_object(robot, "left", [0.40, -0.20], 0.0, 0.17, carry_z=0.25); print(r)
```
CHECK measure: confirm the nose (windshield end) is the +x end in wrist_left; car width ~0.05 → pick
`opening_closed` ~0.045-0.05. Place: car in the box, nose left.

### P5 finish (~150 steps)
```python
print(home(robot, "both"))
```
CHECK: both grippers open (place() opened them; if not: `robot.open_gripper(arm="both")` before), tool points
at home, final topdown: 4 objects in the box, fronts left, box unmoved.

## 3. When a check fails (causes seen in my world)
- `yaw_err_before_descent` > 0.1 / `blocked` True on a pick: the wrist was wound up from a previous object
  (fingers came down turned and landed on the object). Fix: `robot.go_home(arm=...)` then redo the pick
  (measure_object does go_home first by default). ~80 steps.
- `held` False after a pick: missed. Look at the wrist image: object pushed? Re-measure (P?a) and retry once
  with the corrected point; second failure → try grasp offset +-2 cm / grasp_z +5 mm. ~150 steps each.
- turn `error` > 0.15 with `regrasped` True and `held` False: object is lying where it was picked, turned by
  `turned_total`: re-measure and redo pick + turn with delta = wrap(UP - new_angle).
- turn `error` close to +-pi: the object now points the opposite way. Do NOT place. Set it down
  (move down, open), then `turn_with_regrasp`-style: re-grasp and turn by +-pi more.
- `opening_before_release` ~0: object dropped during the carry. Find it (topdown); if it fell in the box with a
  bad orientation, pick it again from the box (reachable strip only) and fix it; if on the table, redo the phase.
- Box moved (corner pixel shifted > 10 px in topdown): cannot be undone safely; do not push it back. Recompute the
  box targets from its new corners (wrist_left view of the near wall) and continue. Prevent: carry_z ≥ 0.18 over
  the box, low carries (0.06) only on paths outside its footprint (the via waypoint).
- Object lands on a wall or half outside: pick it from where it is (if reachable) and drop again 3 cm further in.
- An object knocked over another (e.g. arm passing over the shoe): re-measure that object before its phase.

## 4. Step budget (4800 total; world run of these phases: ~1700 steps incl. repairs)
P1 350, P2 300, P3 550, P4 300, P5 150 → ~1650. Allow at most ~400 extra repair steps per object. If
`steps_left` < 900 before an object starts, do the remaining objects with one attempt each (no re-measure
of things already in the box); at `steps_left` < 250 stop, open both grippers and `home(robot, "both")`.

## 5. What my world could not tell (check on the real robot first)
- Topdown bias (~5-9 cm in +x); every target from the wrist cameras only.
- Shoe length (26 cm guessed) and whether the heel pinch holds the real knit shoe; if the pinch slips, grasp across
  the heel (yaw = front+pi/2, offset -0.08, grasp_z 0.04, along=False) — it is ~8 cm wide, fingers open 9.4 cm.
- Hammer mass / grip: in my world the hammer sometimes slips out of the grip when carried (gripper force); grasp
  as close to the head as the fingers allow (offset 0.10-0.12 from the midpoint) and keep carries low until over
  the drop spot.
- Real wrist joint range: the shoe turn (+83 deg) stalled in my world; expect turn_with_regrasp to be needed.
- Box far-side flaps and the right flap height: keep carry_z ≥ 0.18 near the box; never approach the box from the
  far side.
- Reach at the box: (0.50,-0.31) right and (0.47,-0.155) left are near the limit; `reached` False with error < 1 cm
  is fine; > 2 cm → choose a target 3 cm closer to the arm.
- Colour thresholds of `color_mask` were tuned on my renderings; in real images check `n_pixels` and `bbox_px`
  against what you see, and fall back to clicking pixels + `robot.pixel_to_plane`.

## Status of testing
In my world every skill runs without errors on the API and the plan uses ~1700 steps, but no full run succeeded
yet: shoe lost after the wrist-limit re-grasp, toothbrush/hammer picks missing after earlier phases disturbed them,
hammer slipping in the left grasp. Car pick-turn-place, toothbrush pick-turn, hammer right-arm pick/carry/turn
worked in individual runs. Treat every check above as essential.
