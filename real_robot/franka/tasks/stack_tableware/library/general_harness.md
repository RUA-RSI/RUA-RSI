# Harness: stack_tableware (Franka, real robot)

Every script runs with `robot` defined, from `/workspace` (so `from library.skills... import ...` works).
Images: side camera 960x540, u = column (right = base +y, robot's left), v = row (down = base +x, toward the
side camera). The robot enters the side image from the TOP edge. All positions are metres in the base frame,
table top z = 0.

## 1. Scene and goal
The layout is new in this episode: **never use positions from `frames/`**. What the t0 frame showed (as a guide
to what objects look like):
- **Bowls** (IKEA-style plastic, upright, opening up): rim diameter ~0.15-0.16 m, height ~0.065 m,
  teal / orange / amber-yellow. A 2-bowl stack shows a thin band of the lower bowl's colour under the upper rim
  and is ~1-1.5 cm taller. In t0: teal-in-orange stack (side px ~(210,145)), orange-in-teal stack (~(510,255)),
  single yellow (~(680,115)) -> 5 bowls.
- **Cups** (upside down: closed bottom up, open rim on the table, tapering upwards): ~0.08 m wide at the rim on
  the table, ~0.06 at the top, ~0.09-0.10 m tall; colours white/off-white, teal, orange-red, yellow. A 2-cup stack is
  one cup over another: ~0.12-0.13 m tall with a band of the lower cup's colour at the foot. In t0: white-over-teal
  stack (~(410,100)), orange (~(870,130)), yellow (~(315,355)), white (~(750,360)) -> 5 cups (orange may be 2).
- **White/off-white cups look like the table to a colour detector**: find them by eye (outline and shading) and pass
  their pixels. Count stacked items by the colour bands at their foot.

**Success**: exactly one bowl stack holding every bowl, exactly one cup stack holding every cup, both standing on the
table; nothing fell off. Gripper open, arm at the start posture (`robot.go_home()`). Colours/order/place do not matter.

## 2. Plan (phases)
Steps: budget 12000. Typical costs measured in the world: camera check ~450, measurement ~300, each move of one
cup/bowl unit ~250-350 (incl. wrist look), finish ~80.

### Phase 0: camera check (~450 steps)
```python
from library.skills.calibrate import camera_check
r = camera_check(robot, tip_dz=0.0)   # 9 probe points, x 0.60-0.78, z 0.16-0.23 (the side image top is x~0.5 at z 0.2)
print({k: r[k] for k in ("n_found", "mean_err_px", "mean_offset_px", "refit", "fit")})
print([(p["xyz"], p["err_px"]) for p in r["per_point"]])
```
`tip_dz` = height of the lowest visible fingertip row above the tool point. On the real hand the tool point was set
by a touch test, so 0.0. (In the world, with Panda fingers, the tips are ~2 cm above the tool point: tip_dz 0.018.)
A wrong tip_dz cannot be detected by the fit (it is absorbed into the camera pose and costs ~0.4 x tip_dz of xy
error on the table) - the wrist refine before each grasp is what removes the remaining error.
Check: `n_found >= 6`. If `mean_err_px <= 3` the measured pose is good (no refit). If it refit: `fit.rms_px < 3`,
`fit.shift_m < 0.03` and `residual_px_after` mostly < 3. In the side image the gripper should be where
`robot.world_to_pixel("side", robot.state()["eef_pos"])` says (draw/compare by eye).
If a probe point lands over a tall stack, pass your own `points=[[x,y,z],...]` (>= 8 cm apart, z >= 0.20, spread
over the image). A point straight in front of the side camera (y ~ 0) can have its fingertips hidden behind the wrist-camera body:
it shows a large error alone and is dropped by the outlier pass (fit "n_used"). If n_found < 6: use other points.
World result: perturbed camera (seed 1), 7 found, 6 used, rms 1.8 px, residuals 1.1-2.3 px, ~500 steps. If the fit is rejected (rms > 4 or shift > 5 cm),
keep the measured pose; it is good to ~1 cm, and the wrist refine before each grasp corrects xy.

### Phase 1: measurement (~50-300 steps)
Move the arm out of the way first (home is fine: it is at the image top). Then:
```python
from library.skills.locate import scan_side
robot.go_home()
s = scan_side(robot)
for o in s["objects"]: print(o["colour"], o["bbox"], "top", o["top"], "bottom", o["bottom"], "L", o["left"], "R", o["right"])
```
Look at the side image yourself: list every bowl/stack and every cup/stack (including WHITE ones, not in the list).
For each, take pixels (from the blob or by eye):
- cup unit: `top` (highest point of its top disc) and `bottom` (lowest point of its foot):
  `cup_from_side(robot, top_uv, bottom_uv)` -> `xy`, `top_h` (single ~0.09-0.10, 2-stack ~0.12-0.13).
- bowl unit: leftmost and rightmost points of its rim: `bowl_from_side(robot, left, right, rim_h)` with rim_h 0.065
  (single) / 0.078 (2 stack) / 0.09 (3) -> `xy`, `rim_d` (should be 0.14-0.17; if not, the pixels are wrong).
```python
from library.skills.locate import cup_from_side, bowl_from_side
print(cup_from_side(robot, (297,332), (330,400)))      # example pixels: replace with this episode's
print(bowl_from_side(robot, (127,145), (292,145), 0.078))
```
World findings: the side estimates are only good to ~2-4 cm (bowl xy from the rim extremes was 2-4 cm short in x;
cup heights from `cup_from_side` came out 2-4 cm LOW). So: use them only to choose targets and to aim the wrist
camera; take xy from the wrist view (next phase) and use the nominal heights (single cup top 0.09-0.10, +0.03 per
extra stacked cup; single bowl rim 0.062-0.065, +0.012 per extra nested bowl) unless the side numbers clearly
say a unit is taller. `scan_side` merges touching blobs of different colours (a stack shows as ONE blob): count
the items of a stack by eye from the colour bands.
Check: every object has an xy inside x 0.30-0.80, |y| < 0.55; cups' top_h is plausible; `robot.world_to_pixel`
of each xy at z=0 lands at the foot of the object in the side image. Write down the table of units:
name, kind, count, xy, height.

Choose targets: **bowl target = the bowl unit with most bowls** (tie: the one closest to (0.55, 0)); **cup target
= the tallest cup stack** (tie: closest to (0.55, 0)). Also make sure no target is within 0.12 m of another unit
that will stay (the final stacks must be separate from each other... they only must be two stacks).
Order the moves: nearest-to-target first is fine; move units that block access first.

### Phase 2..k: one move per phase (~250-350 steps each)
Before each grasp, refine xy with the wrist camera, then pick, then place, then look.

Cup (moves the top cup of a unit onto the cup target):
```python
from library.skills.locate import wrist_refine
from library.skills.grasp import pick_cup, place_cup_on
w = wrist_refine(robot, SRC_XY, 0.0)        # z_ref 0: base silhouette of an upside-down cup
print(w)
xy = w["xy"] if w["found"] else SRC_XY
p = pick_cup(robot, xy, SRC_TOP_H, depth=0.03, obstacles=[...other unit xys within 0.2 m...])
print(p)
if p["holding"]:
    print(place_cup_on(robot, TARGET_XY, TARGET_TOP_H, held_h=0.095, depth=0.03))
```
Bowl (moves a whole bowl unit into the bowl target):
```python
from library.skills.locate import wrist_refine
from library.skills.grasp import pick_bowl, place_bowl_in
w = wrist_refine(robot, SRC_XY, SRC_RIM_H); print(w)
xy = w["xy"] if w["found"] else SRC_XY
p = pick_bowl(robot, xy, SRC_RIM_H, rim_d=0.155, direction=(-1, 0)); print(p)
if p["holding"]:
    print(place_bowl_in(robot, TARGET_XY, TARGET_RIM_H, p["offset"], depth=p["depth"], n_held=N_BOWLS_IN_UNIT))
```
`wrist_refine` moves the hand so the object is near the wrist-image centre (the wrist camera looks obliquely) and
segments saturated colours only. Check `found` and `shift_m` (< 5 cm) and look at the wrist image: the object should be
in the middle. For a WHITE cup it will not find it: read the cup's centre pixel in the wrist image and use
`robot.pixel_to_plane("wrist", u, v, 0.0)` (base silhouette, z 0) for its xy.
**Bowl grasp (UNVERIFIED in the world):** in the world the rim pinch slipped every time (rigid Panda pads on the
sloped 27 deg wall stop 4 cm apart: `contact_at_close` True, `opening_at_close` ~0.04, then the bowl stays behind).
The real fin-ray pads conform to the wall, so it may hold - **test it on the first bowl before relying on it**:
`p = pick_bowl(..., depth=0.025)`; then look at the side image with the arm at SAFE_Z: is the bowl hanging from the
fingers? If it stayed on the table: try `depth=0.04` (pads lower on the wall), then `direction` toward +-y,
then inset 0.02. A held bowl gives `opening_at_close` ~0.003-0.01 (wall thickness), not 0.04.
`direction` = side of the bowl where the gripper takes the wall (unit xy from bowl centre). Use the side with no
neighbour within 0.12 m of the rim; default toward the robot (-1, 0).

Check after each move (side image, `robot.observe()`):
- `p["holding"]` True after the pick; after the place, the source unit is gone (or one cup shorter) and the target
  is taller by one cup (~2 cm) / one band of bowl rim (~1.2 cm), standing straight and concentric.
- Update TARGET_TOP_H / TARGET_RIM_H: cups +0.03 per added cup (world nesting step for these tapered cups; check
  the real one from the side image after the first placement), bowls +0.012 per added bowl.
- World: placing an upside-down cup over an upside-down cup with `place_cup_on` (rim lowered 3 cm over the target top)
  stacked it, but it can rest slightly tilted: look at the side image; if tilted, pick it again and place after a
  `wrist_refine` of the target.

## 3. When a check fails
- pick_cup returned holding True but the opening is ~0.05 (not ~0.065-0.075): the fingers caught the cup off-centre
  or caught two items; look at the side image before placing.
- `holding` False after pick_cup / pick_bowl (fingers closed on nothing): xy wrong. Look at the wrist image at
  the end of `wrist_refine` (fingers visible at the image bottom: object should be centred between them). Re-run
  `wrist_refine` with z_ref corrected, or shift xy by what the image shows, retry once (~150 steps).
- Object knocked over (cup lying on its side / bowl tilted on another): a lying cup: grasp it across its body at
  z = 0.035 with yaw perpendicular to its axis, lift, and place it upright over the target? It cannot be turned
  upright with a top-down grasp reliably; instead place it so it at least is not falling off the table, and report.
  Prevention: travel at SAFE_Z = 0.28, descend vertically only, check obstacles before choosing yaw.
- Cup placed but not over the stack (it sits tilted on top or next to it): pick it again (it is the topmost thing
  at that spot) and redo place with the re-measured target xy (wrist_refine on the target first!).
- Bowl landed on the target rim, tilted: pick it by its highest rim side and place again after `wrist_refine`
  of the target with z_ref = target rim height.
- Anything near the table edge (x > 0.80 or |y| > 0.55): never push toward the edge; approach from above only.
- Irreversible: a dropped object off the table. Keep every carried object over the table (x 0.30-0.80, |y| < 0.5).

## 4. Step budget (world: camera check ~500, wrist look ~60, cup move ~250, bowl move ~300, finish ~80)
Camera check 450 + measurement 300 + (units-2) x 350 + repairs + finish 100. Example t0 layout: 5 moves -> ~2600.
Stop repairing a unit after 2 failed retries; keep >= 300 steps for `robot.open_gripper(); robot.go_home()`.
When steps_left < 600: finish (open, home) whatever the state.

## 5. Finish (~80 steps)
```python
robot.open_gripper(); robot.go_home(); print(robot.state()["gripper_opening_m"], robot.state()["steps_left"])
```
Check: opening ~0.08, side image shows exactly one bowl stack and one cup stack, nothing else on the table.

## 6. What the world could not tell (check on the real robot)
- Side camera pose (Phase 0 does it). Wrist mount 2-4 mm.
- Real cup/bowl sizes and heights (read them from `cup_from_side` / `bowl_from_side` of the first units; a 1 cm rim
  height error moves bowl xy by ~4 mm along x).
- How tightly upside-down cups nest (the stack increment) and whether a grasp near the top of a stack lifts one
  cup or both (both is fine: place them together).
- Fin-ray pads grip a thin bowl wall from one side: watch the first bowl lift in the side image (no tilting/slipping).
- The tool point is between the fingertip pads (tcp_offset 0.2 m from the flange, ~2 mm).
