# Harness — cups over blocks (two YAM arms), stage 2 on the real robot

Read this once fully (5 min), then run the phase scripts in order. Every script starts with the same header:

```python
import math
from library.skills.cups import measure_above, move_cup
from library.skills.perceive import locate, locate_disk, block_seen, blob_near_pixel
from library.skills.motion import move, home
H, RT, BZ, TM = 0.097, 0.039, 0.0125, 0.45   # cup height, cup top radius, block centre z, lean for the middle
TD_UV = {"dark_blue": (229, 206), "cyan": (306, 202), "green": (383, 205)}   # blocks in topdown_t0 pixels
```
Variables do **not** survive between scripts: copy the printed numbers into the next script as plain lists,
e.g. `P_cup_left = [0.379, -0.002]`, `P_dark_blue = [0.511, 0.010]` (names used below: P_cup_left, P_dark_blue,
P_cup_middle, P_cyan, P_cup_right, P_green). Keep a running table of them in your notes.

## 1. Scene and goal

Seen in `frames/topdown_t0.png` (u = column, v = row). Image-left = +y = the left arm's side.

| object | topdown px | looks like | estimate (x, y) m | how sure |
| --- | --- | --- | --- | --- |
| cup_left | (215,240) top | yellow plastic cup, **upside down** (closed base with a ring on top, lip at the table) | (0.378, -0.002) | ±1 cm (wrist_left + topdown) |
| cup_middle | (306,234) | same | (0.395, -0.275) | ±3 cm (topdown only) |
| cup_right | (394,240) | same | (0.352, -0.553) | ±1.5 cm (wrist_right + topdown) |
| block dark blue | (229,206) | small navy cube, ~2.5 cm, leftmost | (0.51, 0.01) | x ±4 cm (topdown only, corrected by the bias seen on the other blocks) |
| block cyan (light blue) | (306,202) | small light blue/turquoise cube, middle | (0.515, -0.29) | ±2 cm (both wrist cams, they differ by 2-3 cm) |
| block green | (383,205) | small olive/lime cube, rightmost | (0.475, -0.57) | ±2 cm (wrist_right) |

Cups: top (closed base) diameter ~7.8 cm, rim ~9 cm, height 0.095-0.10 m (H = 0.097 used). Gripper opens to 9.4 cm,
so a grasp across the top has only ~7 mm per side: **measure before every grasp**.
The topdown camera's pose is off: it shows the blocks ~8 cm further (in x) than the wrist cameras do. Never use
`pixel_to_plane("topdown", ...)` for a grasp; use it only to see *whether* something is there, near the pixels above.

Mapping (fixed by the order, remember it): **cup_left → dark blue, cup_middle → cyan, cup_right → green.**
So: green is under cup_right, dark blue under cup_left, cyan under cup_middle.

Success contract (see contract.md): (a) cover dark blue, then cyan, then green, each with a cup resting upside down
over it, all three covered at once; (b) then uncover green, then dark blue, then cyan (cup lifted off and set down
upside down elsewhere — we put it back on its original spot); (c) both arms home. A cup must never be turned over
or dropped on its side; blocks must not be knocked away (a knocked block cannot be covered correctly).

## 2. Phases

Arm use: **left arm** for cup_left/dark blue and cup_middle/cyan (with lean `tilt=TM`, the middle is at the left
arm's reach limit), **right arm** for cup_right/green. The idle arm stays at home. Step costs are from the world.

### Phase 1 — measure cup_left and dark blue (left arm, ~60 steps)
```python
r = measure_above(robot, "left", [0.378, -0.002, H], "yellow", H, radius=200, r_top=RT); print(r)
b = measure_above(robot, "left", [0.51, 0.01, BZ], "dark_blue", BZ); print(b)
```
Check: both `ok: True`; `history[-1]["uv"]` near `expected_uv` was found; xy moved < 4 cm from the guess between
iterations. Look at wrist_left: the yellow cup top and the navy cube are in view. Set
`P_cup_left = r["xyz"][:2]`, `P_dark_blue = b["xyz"][:2]`.
If `ok: False`: look at the wrist image, find the object by eye at pixel (u,v), and use
`robot.pixel_to_plane("wrist_left", u, v, z)` (z = H for a cup top, BZ for a block) as the new guess; rerun.
If the dark blue blob is found but the image shows it is the cyan block (lighter, more turquoise; it lies at
y ≈ -0.28), the guess was wrong: dark blue is the one at y ≈ 0 (directly ahead of the left arm, behind cup_left).

### Phase 2 — cover dark blue with cup_left (left arm, ~110 steps)
```python
r = move_cup(robot, "left", P_cup_left, P_dark_blue, cup_h=H); print(r)
print(block_seen(robot, "left", "dark_blue", P_dark_blue + [BZ], td_uv=TD_UV["dark_blue"]))
```
Check: `ok True, held True`, `held_opening` 0.07-0.092 (cup diameter at the grip; ~0 = missed); `opening_after_carry` same
(cup still held). Cameras: topdown shows a yellow cup where the navy cube was (around px (229,206) the navy cube
is gone); `block_seen` → `wrist False, topdown False`. Cup standing straight (top face round in topdown).
Failures: see section 3.

### Phase 3 — measure cup_middle and cyan (left arm, ~80-130 steps)
```python
r = measure_above(robot, "left", [0.395, -0.275, H], "yellow", H, radius=200, r_top=RT); print(r)
b = measure_above(robot, "left", [0.515, -0.29, BZ], "cyan", BZ, tilt=TM); print(b)
```
Check as phase 1. The cup measured must be the middle one (y ≈ -0.27, not cup_left now at the dark blue spot,
y ≈ 0.01). If the cyan measurement returns a point at y > -0.1, it found the dark blue cube: rerun with a smaller
`radius=60`. Record `P_cup_middle`, `P_cyan`.

### Phase 4 — cover cyan with cup_middle (left arm, lean TM, ~110 steps), then left arm home (~40)
```python
r = move_cup(robot, "left", P_cup_middle, P_cyan, cup_h=H, tilt=TM); print(r)
print(block_seen(robot, "left", "cyan", P_cyan + [BZ], td_uv=TD_UV["cyan"]))
home(robot, "left", max_steps=80)
```
Check as phase 2 (cyan gone at px (306,202), a cup there). With the lean, `held_opening` reads a bit wider (≤0.09).

### Phase 5 — measure cup_right and green (right arm, ~55 steps)
```python
r = measure_above(robot, "right", [0.352, -0.553, H], "yellow", H, radius=200, r_top=RT); print(r)
b = measure_above(robot, "right", [0.475, -0.57, BZ], "green", BZ); print(b)
```
Record `P_cup_right`, `P_green`.

### Phase 6 — cover green with cup_right (right arm, ~100 steps)
```python
r = move_cup(robot, "right", P_cup_right, P_green, cup_h=H); print(r)
print(block_seen(robot, "right", "green", P_green + [BZ], td_uv=TD_UV["green"]))
```
Check: all three blocks hidden now; three cups stand upside down in a row near x ≈ 0.5 (topdown: three yellow
circles roughly where the blocks were, none of the three cube colours visible). **Only go on to uncovering when all
three are covered** (if one is not, repair it first — section 3).

### Phase 7 — uncover GREEN (right arm, ~30 + 110 steps), then right arm home
```python
m = measure_above(robot, "right", P_green + [H], "yellow", H, radius=200, r_top=RT, iters=1); print(m)
r = move_cup(robot, "right", m["xyz"][:2], P_cup_right, cup_h=H); print(r)
print(block_seen(robot, "right", "green", P_green + [BZ], td_uv=TD_UV["green"]))
home(robot, "right", max_steps=80)
```
Check: green cube visible again (wrist True; topdown True near (383,205) once the arm is home), cup_right standing
upside down at its old spot, and the other two cups untouched (still hiding dark blue and cyan).

### Phase 8 — uncover DARK BLUE (left arm, ~40 + 120 steps)
```python
m = measure_above(robot, "left", P_dark_blue + [H], "yellow", H, radius=200, r_top=RT, iters=1); print(m)
r = move_cup(robot, "left", m["xyz"][:2], P_cup_left, cup_h=H); print(r)
print(block_seen(robot, "left", "dark_blue", P_dark_blue + [BZ], td_uv=TD_UV["dark_blue"]))
```
Check: `wrist True` for dark blue (the left arm hides it from the topdown camera at this moment, so topdown False
is normal here); cyan still covered.

### Phase 9 — uncover CYAN (left arm, lean TM, ~60 + 115 steps)
```python
m = measure_above(robot, "left", P_cyan + [H], "yellow", H, radius=200, r_top=RT, iters=1, tilt=TM); print(m)
r = move_cup(robot, "left", m["xyz"][:2], P_cup_middle, cup_h=H, tilt=TM); print(r)
print(block_seen(robot, "left", "cyan", P_cyan + [BZ], td_uv=TD_UV["cyan"]))
```
Note the measured cup must be the one over cyan (y ≈ -0.28), not the cup just put back at cup_left's spot.

### Phase 10 — both arms home (~60 steps)
```python
s = home(robot, "both"); print(s["left"]["eef_pos"], s["right"]["eef_pos"], s["steps_used"])
for c in TD_UV: print(c, blob_near_pixel(robot, "topdown", c, TD_UV[c], radius=25))
```
Check: eef ≈ (0.255, 0, 0.157) and (0.255, -0.611, 0.157); topdown shows all three cubes and three upright cups.

## 3. When a check fails

| symptom (printed / seen) | likely cause | repair (cost) |
| --- | --- | --- |
| `measure_above` ok False | object out of the wrist view, or colour thresholds don't match the real light | find it by eye in the wrist frame, `robot.pixel_to_plane(cam,u,v,z)`; rerun with that guess (30 steps). Last resort: topdown pixel + `pixel_to_plane("topdown",u,v,z)` and subtract ~0.08 in x (blocks) / ~0.015 (cups) |
| measured point jumps > 4 cm between iterations, or lands on another object | blob of another object (other cup, the other blue cube, arm cable) | rerun with `radius=60` and a better guess |
| `move_cup` reason `landed_on_top` | cup xy off by > 1 cm, fingers on the cup top/rim | re-measure the cup (`measure_above(..., r_top=RT)`, 30 steps), retry (110). Nothing moved. |
| reason `missed`, `held_opening` < 0.03 | fingers closed beside the cup (xy off) or cup shorter than H (grip below the top fine; if H is too large, the fingers close above the cup) | look at wrist frame/topdown: cup still in place? re-measure, retry. If it misses twice at the same spot, retry with `cup_h=H-0.015` |
| `held True` but `opening_after_carry` < 0.03 | cup slipped out while carrying | find the cup in topdown: if it stands upside down, re-measure it and pick it again; if it fell on its side the task is lost — stop being clever, still finish the rest and go home |
| block still visible after a cover (`block_seen` wrist/topdown True) | cup placed off the block (block xy off) or the block was pushed | look at topdown: cup next to the block → re-measure the block (now in front of the cup) and move the cup again with `move_cup(robot, arm, cup_xy_measured, block_xy_new)` (150) |
| block pushed / knocked by the cup rim while lowering | lift too low or block mis-measured | re-measure block, cover again. Do not try to push it back. |
| `reached False` with `planned False` (middle) | at the reach limit | already using `tilt=TM`; try `tilt=0.55`, or shift the target 1 cm towards the arm (a 2.5 cm cube still fits under the 7.8 cm cup) |
| `reached False`, error < 1 cm | normal real-arm shortfall | ignore |
| SafetyStop | arms closer than 10 cm / out of workspace | send the idle arm home first |

Irreversible mistakes to avoid: **uncovering in the wrong order** (before each uncover, confirm in the topdown or
the wrist frame which block is under the cup you are about to lift — use the mapping, green first); **covering out
of order** (do not touch cup_right before dark blue and cyan are covered); **tipping a cup** (never lift with a
partial grasp: if `held_opening` > 0.092 or the cup looks tilted in the wrist frame, put it down and regrasp).

## 4. Step budget (2400)

| phase | world | allow |
| --- | --- | --- |
| 1 measure L | 55 | 120 |
| 2 cover dark blue | 110 | 250 |
| 3 measure middle | 80-130 | 200 |
| 4 cover cyan + home | 150 | 300 |
| 5 measure R | 55 | 120 |
| 6 cover green | 100 | 250 |
| 7 uncover green + home | 180 | 300 |
| 8 uncover dark blue | 160 | 280 |
| 9 uncover cyan | 175 | 300 |
| 10 home | 60 | 80 |
| total | ~1200 | 2200 |

Rule: if `steps_left` < 900 when uncovering has not started, skip remaining re-measurements (use P values) and do
at most one repair per phase. Always keep ≥ 100 steps for phase 10 (home).

## 5. What the world could not tell — check on the real robot

World tests that passed with this exact plan: nominal world, 3 shifted worlds (objects moved 1-2 cm), cups 9.0 cm
and 10.5 cm tall (plan assumes 9.7), cups 8.6 cm wide at the top (held_opening then reads ~0.086-0.090), dark blue
4 cm further at x = 0.55. Each run used 1150-1270 of 2400 steps. What it could not test:

1. **Cup height and top width**: fitted 0.095-0.10 m tall, top Ø ~7.8 cm. In phase 1, look at wrist_left while
   hovering: the cup top should look round with the gripper 18 cm above. On the first grasp, watch `held_opening`
   (= cup width at the grip height) and the down move's final z (if blocked high, H is smaller than thought).
2. **Dark blue block x** (topdown only, 0.47-0.55 plausible): trust the phase-1 wrist measurement.
3. **Colour thresholds** (perceive.color_mask) were tuned on the t0 frames only; under different light the cyan/dark
   blue split (g/b ratio 0.76) may misclassify. Identity by position is safer than by hue: dark blue left (y≈0),
   cyan middle (y≈-0.28), green right (y≈-0.57).
4. Cup friction/weight: does the cup stay in the fingers while carried with the lean (middle)? Check
   `opening_after_carry` and the wrist view after the lift.
5. Whether a cup lowered over a block sits flat (a block under the rim would make it tilt): check the cup top looks
   round and level in topdown after each cover.
