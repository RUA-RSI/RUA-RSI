# Harness: dice_plates (count the plates, turn the die so that number is on top)

Read this first. Every phase is one short script. After each one, look at the printed dict **and** both camera images.
Import skills like this: `from library.skills.locate import find_die_side` (run from /workspace).

## 1. Scene and goal
- **Plates**: round, about 23 cm across (radius about 0.115 m), standing in 1 or more **stacks** on the table. In the t0 frame there are two stacks:
  dark navy (side px ~(362,205), xy about (0.52,-0.13)) and teal (px ~(684,193), xy about (0.52,0.19)). Under each top plate
  a **thin orange/yellow rim of another plate** shows at the edge nearest the camera (the bottom of the side image), so t0 probably has
  2 + 2 = 4 plates. **That count is not certain from above.** Plates are about 1-2 cm thick per layer. Each plate has its own colour,
  so the different-coloured rims are what you count.
- **Die**: a red foam die with black pips, **about 8 cm on a side** (measured from the side image, ±0.5 cm). It is too big
  to grasp (the gripper opens 8 cm), so **it is turned by rolling it**: `roll_die` presses the closed fingertips down on the top face
  near the leading edge and drags them along an arc around the leading bottom edge. Rolling toward direction **dir**:
  top → +dir side, +dir face → bottom, bottom → −dir side, and **the −dir face (the trailing face) → top**.
  The die moves about 4 cm (up to 8) along dir. Opposite faces add up to 7 (1-6, 2-5, 3-4).
- **Layout changes every episode.** Never use the positions above; measure everything again (phase 2).
- **Success** (task's words): the die rests on the table, *not on a plate*, with the face that has as many dots as there are
  plates facing up; gripper open; arm back in its start posture. See `contract.md`.
- Side image orientation: image top = toward the robot (small x), image right = robot's left (+y), image bottom = toward the side camera (large x).

## 2. Phases

### Phase 0: camera check (about 450 steps)
```python
from library.skills.calibrate import camera_check
if robot.observe()["cameras"]["side"]["calib"].get("pos") is None:   # should already be set on the station
    robot.set_camera_pose("side", [0.82787, -0.00786, 0.64012], [[0.018428, -0.945408, 0.325369],
                          [0.999826, 0.018407, -0.003143], [-0.003017, 0.32537, 0.945582]])   # measured (ChArUco)
r = camera_check(robot); print({k: r[k] for k in ("mean_before_px","before_px","missed","fit","applied","after_px")})
```
Check: `mean_before_px` < 4 means the measured pose is fine. If not, `applied` should be True with `fit.rms_px` < 3 and `after_px` all small.
If `fit.shift_m` > 0.03, something is wrong: a wrong detection, maybe a green object. Look at `before_px` for an outlier, and re-run
with `points=` that leaves that point out. If more than 3 points are in `missed`, the gripper was not found. Pass `points=` higher
or more central, e.g. z 0.15-0.25, x 0.45-0.70, |y| < 0.25. Never hover lower than 6 cm above the top of an object.

### Phase 1: find the stacks and the die (0 steps)
```python
from library.skills.locate import find_stacks, find_die_side
robot.go_home(); print(find_stacks(robot)); print(find_die_side(robot))
```
Check: there should be one stack per round plate pile you see in the side image (compare `pixel`), each with `radius_m` about 0.10-0.13.
Small or reddish blobs (the die's shaded side faces) are listed in `rejected`, not in `stacks`: check that no real stack ended up there
(a real stack has radius ~0.115). If one did, add it by hand: `STACKS.append({"xy": [..], "radius_m": 0.12})`.
A blob much bigger than that is two touching stacks or a shadow; use what you see. The die `pixel` should be on the red cube.

### Phase 2: count the plates (about 150-300 steps per stack)
First zoom in on each stack in the side image (crop around its `pixel`, upscale 3x). Count the coloured rims at the edge
nearest the camera (the image-bottom edge of the ellipse). Then look at each stack from the side with the wrist camera:
```python
from library.skills.locate import view_stack
print(view_stack(robot, stack_xy=[X, Y]))   # from phase 1
```
Then look at the wrist image. The stack is seen nearly side-on: count the plate edges, i.e. bands of different colour stacked
vertically. If `ok` is False, try `view_stack(robot, [X,Y], dist=0.28, eye_z=0.16)`. Do this for every stack, then
`robot.go_home()` (needed before any push: the hand is tilted after view_stack).
**N = total over all stacks (1..6).** If the side view and the wrist view disagree, take a second wrist view from another azimuth
(`azimuths_deg=(90,)` or `(270,)`). Do not guess: the whole task depends on N.

### Phase 3: measure the die from above (about 60-120 steps)
```python
from library.skills.locate import refine_die_wrist
d = refine_die_wrist(robot, die_xy=[X, Y], die_size=0.08); print(d)
```
Check: `found` True, `sides_m` both 0.07-0.09, `top_pips` matches the pips you can count yourself in the wrist image (trust your own eyes).
Write down xy, yaw (the faces' rotation) and the top number T. If the die is not in the image, go_home, run `find_die_side` again, and retry.

### Phase 4: decide the next roll (0 steps)
```python
from library.skills.tip import tip_plan
from library.skills.dice import choose_roll
plan = tip_plan(die_xy=d["xy"], die_yaw=d["yaw"], die_size=0.08, stacks=STACKS)   # STACKS = find_stacks(...)["stacks"]
for i, p in enumerate(plan): print(i, p)
print(choose_roll(top=T, n=N, options=plan, last_dir_rad=LAST))   # T = top you counted, LAST = dir of the previous roll or None
```
`choose_roll` implements the strategy below (it returns `dir_rad` and `repeat`: 2 means roll twice the same way,
re-measuring after each). Check its choice against the rule yourself.
The 4 directions are the face normals: indices k and k+2 are the same axis with opposite signs. Use only `ok` ones. If a stack shows
`maybe_merged` (two stacks merged into one huge blob), its radius is too big and blocks everything. Then pass your own
`stacks=[{"xy": [..], "radius_m": 0.12}, ...]` read from the image.
Strategy (T = top now, N = plate count):
- T == N: go to phase 6.
- T == 7-N (N is underneath): two rolls along the same axis, same sign.
- Otherwise N is on a side face. Roll along any ok direction k. The new top is the face that was behind the push.
  - If it is N, done.
  - If it is 7-N, N is now underneath: two more rolls along one axis.
  - Otherwise N is on the other axis: roll along k+1 or k+3. If that is still not N, N is now underneath: two more rolls.
  This takes at most 5 rolls.
- Optionally, to save rolls, look at the side faces first:
  `look_at(robot, eye=[x - 0.22*cos(a), y - 0.22*sin(a), 0.17], target=[x, y, 0.04])` sees the face looking toward −(cos a, sin a).
  Then `robot.go_home()`.
Plan the landing points: the die must end **on bare table, not on or touching a plate**. Keep it inside x 0.35-0.75, |y| < 0.4.
If rolls drift it toward a plate, roll the other way along the same axis (that undoes the last roll).

### Phase 5: roll (about 350 steps per roll) and check
```python
from library.skills.tip import roll_die
from library.skills.locate import refine_die_wrist
robot.go_home()
t = roll_die(robot, die_xy=d["xy"], die_size=0.08, dir_rad=DIR); print(t)
d = refine_die_wrist(robot, die_xy=t["expected_xy"], die_size=0.08); print(d)
```
Check: `top_pips` should be the face you expected, and your own count of the pips in the wrist image should agree.
`sides_m` ≈ [0.08, 0.08]: the die is flat. `reached` False alone is normal (the fingertips are blocked by the die while
pressing). Always use the *measured* `d["xy"]` for the next roll, never `expected_xy`. Repeat phases 4-5 until top == N.
### Phase 6: finish (about 60 steps)
```python
from library.skills.tip import finish
print(finish(robot))
```
Check: gripper_opening_m ~0.08, eef_pos ~ (0.36, -0.01, 0.29) (the home tool point). Side image: die on bare table, N pips on top. Stop.

## 3. When a check fails
- **The top did not change and the die barely moved** (the fingertips slipped over the top): roll again with `press=0.010`.
  Make sure `d["xy"]` was measured, not expected.
- **The top did not change and the die slid several cm**: roll again with `from_edge=0.010`, `press=0.010`.
  Fallback: `tip_die(...)` (a side push at the top edge, `push_height_frac=0.95`; plan it with `tip_plan(..., pusher=True)` so the space behind the die is checked). In the world it only slid.
- **The die is on an edge / tilted** (`sides_m` unequal or > 0.09, or the side image shows a non-square top): roll again in the
  same direction from where it is, or `tip_die` with a small push.
- **`top_pips` disagrees with what you see**: trust your own count. Glare and the fingertip shadow can add or hide a blob.
  `dark_blobs` > `top_pips` means side-face pips were seen and dropped.
- **The die landed against or on a plate**: roll it back (the opposite direction) onto bare table. Never `finish` with the die on a plate.
- **A plate stack was knocked or moved**: the count does not change; re-run `find_stacks` before planning the next roll.
- **`choose_roll` says "no safe direction"**: print `tip_plan(...)` and read `why`. If only a landing near the table
  limits blocks it, pass wider `table_x=(0.28, 0.82)` / `table_y=(-0.5, 0.5)`; never widen past a plate (`hits stack`).
  If every direction lands on a plate, roll once along the least-blocked axis away from the plates first (it changes the top,
  then re-plan; the strategy recovers from any top face).
- **Die not found** (`found` False): `robot.go_home()`, `find_die_side(robot)`, then `refine_die_wrist` at that xy.
- **`view_stack` returns ok False**: try `dist=0.30, eye_z=0.22`, or other `azimuths_deg`. Never lower the hand next to a stack below 8 cm.

## 4. Step budget (12000)
Camera check ~400 (8 points), find 0, plate views ~80 per stack, die measure ~100, each roll+check about 450 (worst case 4 rolls ≈ 1800), finish ~100.
Measured in my world (test_plan.py, 6 layouts, perturb seeds 1-3): 770 steps (no roll) to 2135 steps (3 rolls). Expect up to ~3500 on the real robot with retries.
If you have used more than 9000 steps, stop repairing: make sure the die is on the table and run `finish`.
Always leave at least 300 steps for `finish`.

## 5. What my world could not tell (check on the real robot)
- The side camera pose (phase 0 checks this). Plate thickness and how they nest: count colours/edges, not height.
- The die size (8 cm from the image). Whether the real foam die rolls under the pressing fingertips. In the world `roll_die` worked every time,
  while side pushes (`tip_die`) only slid it. Contact physics is the least trustworthy part of my world, so check the very first roll carefully.
- How hard pressing 6 mm into the foam top is for the fin-ray tips. If the fingers bend a lot or the station refuses, use press=0.003.
- The TCP is about at the fingertip ends (the station's touch test). The camera check uses the lowest green pixel as the tool point.
- How the red mask behaves under the real light. If `top_pips` is wrong, read the pips yourself.
- **Camera check in the world:** my world's rendered side camera was offset about 21 px (vertically, the same for every perturb
  seed: probably my renderer ignores the principal point, cy = 288 vs 270) from its calibration. `camera_check` found it
  (`mean_before_px` ≈ 22) and the refit brought it to rms 2.8-5 px; all 8 default points (z 0.15-0.24) were detected. If the first fit
  has rms > 6 it drops the worst point once (`dropped`) and refits. On the real robot expect ~10 px before (1 cm). If the fit is
  still not applied, carry on anyway: the side camera is used only to find things roughly; the wrist camera (encoder-based, 2-4 mm)
  measures the die before every roll, and `refine_die_wrist` re-looks up to 3 times. In my world, runs without an applied fit also succeeded.
- **Plate count:** my world's plates are simple coloured discs 12 mm thick. Real plates nest, so in a side view the stacked
  rims are thin bands. Count the colour changes and rim lines; do not divide a height by a thickness.
- **Pip counter:** it is tuned for black pips on red under even light. Always confirm by eye.

## 6. Files
`library/skills/`: `calibrate.py` (camera_check), `dice.py` (choose_roll), `locate.py` (find_stacks, find_die_side, refine_die_wrist, look_at,
view_stack), `tip.py` (tip_plan, roll_die, tip_die, finish), `vision.py` (helpers). `test_plan.py` is the automatic dry run of
these phases (in my world it is given N; you count N yourself).

## 7. Irreversible mistakes and how to avoid them
- **A wrong N** cannot be fixed by any roll. Count every stack twice (side-image rims zoomed in, and the `view_stack` wrist view);
  a top plate can hide a plate of the same colour under it: look for the rim lines / steps in the wrist side view, not colours alone.
  If unsure between two values, take a second wrist view from another azimuth before rolling.
- **The die on a plate at the end** fails. `tip_plan` refuses landings within plate radius + 6 cm + 3 cm margin; still look at
  the side image after every roll, and roll back (opposite direction) if the die touches a plate.
- **Knocking a stack over** scatters plates (the count stays the same, but stacks move): never hover the hand below 8 cm next to a stack;
  re-run `find_stacks` after any contact.
