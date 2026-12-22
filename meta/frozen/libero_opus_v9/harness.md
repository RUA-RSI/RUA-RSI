# Harness: tabletop manipulation with a Panda (one live episode, no reset)

Read this once, then act. A clean pick+place costs 100-170 steps; one knocked-over object plus
recovery can eat the whole episode, so get each grasp right the first time.

## 0. Frames and conventions (measured, reliable)
- World frame, metres, z up. The agentview usually sits at +x looking toward -x:
  **image right = world +y, left = -y, bottom = +x (near the camera)**. Check with `world_to_pixel`
  once. "Left/right" in an instruction normally means image left/right; "east facing north" = +y.
- Fingers open along world y at yaw 0; at yaw ψ the closing direction is (-sin ψ, cos ψ). Yaw ψ and
  ψ+π grip identically. Max opening ≈ 7.8 cm. Opening after close: 1-1.5 mm = missed; > 2.5 mm =
  holding (a thin bowl wall reads 3.2-3.6 mm; re-grasping it as a "miss" wasted 40 steps).
- `eef_pos` = point between the fingertips. Fingers are ~4.5 cm long: keep the eef above
  (object top − 4.5 cm) or the hand lands on the top and knocks the object over.
- Wrist camera: ~5.5 cm toward +x and ~9 cm above the eef (the object under the gripper is at the
  bottom-centre of its image). Use depth+calib, not pixel centres. Agentview RGB can show ghosts and
  be foggy/noisy/dim; the depth point clouds are still good. The arm links are not drawn.
- `robot.observe()` is free. `step_raw` rotates about world axes (~0.08-0.1 rad/step);
  `move_to(yaw=None)` keeps a tilt.
- **Cost**: `move_to` ≈ 1 step per cm (often more with a load), open/close ≈ 8-15 each, `pick` ≈ 60-110.
  A 220-step budget allows one pick, one carry, one release. Always pass `tol≈0.01` and a `max_steps`
  cap: a stalled `move_to` burns all its `max_steps`. `go` moves in 10-step chunks and stops when a
  chunk gains < 3 mm (prints `go: stopped`).

## 1. Skills
```python
from library.skills.perception import scan, measure, measure_round, describe, points, cloud
from library.skills.manip import pick, place, go, travel, lift_to, open_ok, pinch_side, path_top
from library.skills.articulated import front_grasp, pull, tilt_to, approach_axis
```
- `scan(robot, xlim, ylim)` → blobs standing above the main surface (both cameras' depth, gripper
  removed): `centre`, `top_z`, `support_z`, `height`, `length`/`width` (along/across the major axis),
  `x_extent`, `y_extent`, `grasp_yaw`. Touching objects merge into one blob.
- `measure(robot, xy, radius)` → the blob at/near xy (None if none); a blob larger than `radius` is
  re-split at half height. On a flat thing (plate, tray) touching a taller one it removes the taller
  one (`[low part ...]`); else pass `exclude=[((x, y), r)]`. `z_max=` ignores points above a height
  (the object you hold); `support=` forces the surface height.
- **Round destinations (plate, round bowl/pan): `d = measure_round(robot, xy, 0.10)`.** It fits a
  circle to the outline, so a touching neighbour or the held object hiding part of it does not pull
  the centre (`measure` was 3-4 cm off on merged plates; a bowl 4 cm off a plate's centre fails).
  Check the printed `circle r=` matches the visible size; "circle fit failed" = judge by eye.
- **Read every printout**: a measured `h`/`len` very different from before for the same thing means
  you measured a different object (the can inside the basket). Don't aim with it.
- `pick(robot, xy, grasp_z=None, yaw="auto", offset=(0,0), radius=0.07)`: measures, opens, hovers 8 cm
  above the top, **waits and re-measures (the object may have moved; points above the hand are
  ignored)**, corrects, descends, closes, lifts. Returns `hold` = {held, opening, grasp, centre,
  bottom_below_eef, object}. Default grasp: mid-height but never below top − 4.5 cm.
  `yaw="auto"` turns the fingers across the narrow side of elongated objects; round ones keep yaw.
  Check the printed grasp z and `hold["held"]`. With `offset="auto"` the wall is chosen once, at the
  first measure (re-choosing at the hover flipped walls, swept the hand across and knocked a mug over).
  After the lift it measures how low the held object really hangs (`pick: held object hangs ...`):
  a wall-pinched object slips and tilts 2.5-4 cm lower than at the grasp; `bottom_below_eef` is then
  the measured value, so `place` releases at the right height and carries high enough.
- `place(robot, xy, surface_z, hold, clearance=0.015, z_travel=None, dest=None)`: carries (up first,
  then across), hovers, **re-measures `dest` and follows it if it moved** (a `measure_round` dict is
  re-fitted as a circle), lowers until the object's bottom is `clearance` above `surface_z`, opens,
  retreats up. It keeps the grasp-to-centre offset, so the object's centre lands on `xy`.
  It raises the carry height itself when the held object's swept footprint passes something taller
  (`path_top`; the arm is not counted). If a printed `obstacle top` is far above everything you
  scanned, pass `z_travel` = tallest thing on the way +
  `bottom_below_eef` + 4 cm.
- `place` prints **CARRY STALLED** and returns without descending when the carry stops > 3 cm short:
  the held object or the 20 cm-wide hand drags on something. Look at the images, then detour.
- **Tall obstacle (cabinet, shelf, box > 10 cm) beside or across the carry line**: going over it
  needs the held object's lowest point (tilted, off-centre grasps hang lowest on the far side)
  > obstacle top + 5 cm, and high reaches far out are slow and stall. Prefer an L-shaped route on the
  free side: lift ~8 cm above everything low, move away from the obstacle until the hand (± 0.105 m
  along the closing direction) and the held object clear its footprint by 3 cm, go across past it,
  then over the destination; pass the corners as separate `go` calls and `place(..., z_travel=...)`
  for the last leg. Pinch the wall that puts the hanging object on the side away from the obstacle.
  Plan this before the pick: a pick costs 60-90 steps, and a 220-step budget has no room for a
  stalled carry.
- `pick`/`place` print **BLOCKED** and return (no close / no release) when the descent stalls > 2 cm
  short or drifts > 1.5 cm: something is in the way. Change side, yaw, offset or height before
  retrying; closing/opening after a stall knocked over and wedged objects in earlier runs.
- `go(..., yaw=...)` turns in place first when the yaw changes > 0.3 rad (turning while moving drags
  the gripper 2-3 cm sideways).

**Destinations move during the episode** (3-6 cm, often while the gripper is busy with the pick):
measure the destination **after** the pick, in the same script as `place`, and pass `dest=d`. Use
`pick`/`place` rather than hand-written `go()` sequences: their hover re-measure catches moved objects.

```python
from library.skills.perception import measure, measure_round, describe
from library.skills.manip import pick, place
h = pick(robot, (tx, ty))
if h["held"]:
    zb = robot.state()["eef_pos"][2] - h["bottom_below_eef"]     # held object's bottom
    d = measure(robot, (dx, dy), 0.08, z_max=zb - 0.01); print("dest", describe(d))  # measure_round if round
    place(robot, d["centre"], d["top_z"] + 0.01, h, dest=d)
print(robot.state())
```
Variables do not survive between scripts: print `hold` and paste the numbers into the next script.

## 2. Phase plan
1. **Identify** (no steps): read the instruction; crop/zoom both cameras; readable label text decides.
   **When it picks one of several look-alikes by a reference ("the X on/next to Y", "between"),
   identify Y first by its own kind and shape** (a small round dish is not a flat box), then the X
   by it; a look-alike on the wrong support was picked once and the episode failed. Compare
   `frames/*_t0..t2`: the scene can change after the first frames, so re-measure right before acting.
   One `scan` over the whole table (x −0.45..0.25, y −0.45..0.45); match blobs to the image with
   `world_to_pixel`. If the agentview misses part of the workspace, raise the gripper (table+0.45)
   for a wrist overview.
2. **Plan** each object: grasp type, destination point, release height, carry height.
   Multi-object: plan all drop spots first; do the cheap/safe subtask first.
3. **Pick**. If `held` is False, `measure` again (free) and retry once with changed numbers.
4. **Place** with `dest=d`, d measured right after the pick.
5. **Verify** from fresh frames: `measure` the destination again from scratch and the object. Its
   centre should be within ~3 cm of the destination's centre (in a container: inside its walls,
   below its rim) and upright. Resting tilted on a rim is a failure: regrasp while steps remain.
   The goal counts at any step: once it holds, retreat up and stop.

## 3. Grasp types (by measured width = across the narrow side)
- **≤ 7 cm** (cans, boxes, bottles): straight down, centred. Lying cylinders/boxes: `yaw="auto"`,
  grasp z = top − radius. Tall cartons slip at mid-height under fast moves: grasp deeper.
- **Tall (> 12 cm, bottle)**: grasped 4.5 cm below the top. Carry just high enough that its bottom
  clears everything (+5 cm); a neck grasp slips on fast long high moves.
- **Wider than 7.5 cm, with a rim (bowl, mug, pot)**: pinch the wall, `pick(robot, xy, offset="auto")`.
  `pinch_side` tries the ±y walls (yaw 0) and ±x walls (yaw π/2) and picks one where the 20 cm-wide
  hand and the outer finger clear every neighbour; grasp_z = top − 0.033 (mug: pass top − 0.035).
  Manually: `yaw=0, offset=(0, ±(r − 0.012))`; avoid handles. The object then hangs off-centre and
  tilted; `place` keeps the offset.
- **Handles**: `pinch_side` does not see handles. If the object has one, check the printed choice: pinch
  the wall opposite or 90° from it (manual `offset`); the handle biases the blob centre ~1 cm toward it.
- **Mugs held by one wall tip over easily**: release LOW (`clearance=0.005`) exactly over the centre,
  never over a rim; open, `wait`, lift straight up. A handle along ±x can be grasped instead.
- Never squeeze a wide cylinder across its diameter above its equator: it wedges in the fingers.

## 4. Destinations
- Measure centres from depth, not agentview edge pixels (6 cm off at the image edge). If the
  destination is cut off or hidden by the arm, hover ~25 cm above it and measure with the wrist camera.
- Plate/tray/board: `surface_z = d["top_z"]`, aim at its centre. Stack: the lower object's `top_z`,
  clearance 0.005-0.01. "On top of" a cabinet/shelf: `surface_z` = that top.
- Container (basket/box/bin): `surface_z = rim top + 0.01`; aim ≥ (object radius + 2 cm) inside its
  walls; release 1-3 cm above the rim (lower drags it). A second object: reuse the first rim
  measurement, follow only its shift, and drop on the opposite half, never on the first object.
- Slot/compartment: compare the held footprint plus ~1 cm per finger with the opening; turn so the
  fingers close along the slot's long side; grasp high, lower until the bottom is 2-3 cm inside.
- Rack/holder: look at its geometry first. An upright bottle released on a sloped/slatted rack slides
  off; one that holds bottles lying down needs the bottle lying, its axis along the grooves.
- "Next to / left of X": (half sizes of both + 3 cm) from X's centre that way, on the table.
- After each placement re-`measure` the destination: placing can push it.

## 5. Articulated and other actions
- **Drawer / handle on a vertical face**: grasp from the front (bars stacked ~7 cm apart cannot be
  reached from above: the hand hits the upper one).
  ```python
  g = front_grasp(robot, handle_xyz, out_dir)   # out_dir: horizontal unit vector OUT of the face
  if g["held"]: pull(robot, out_dir)             # pulls up to 17 cm, stops at the end stop
  robot.open_gripper(steps=8)                    # then back off along out_dir and go up
  ```
  Check its printed `error` (< 5°) and `closing axis` (|z| > 0.8). Measure the bar from depth slices
  of `points` (it sits ~1.5-3 cm out from the face). **Open or close fully, to the end stop**: part-way
  can count as not open. Close = push the front back with the closed gripper along -out_dir until it
  stops. The moving drawer pushes neighbours standing next to it.
- **Out of a container/drawer/shelf**: lift straight up until the object's bottom clears the walls
  + 3 cm, then move across.
- **Door / knob / lever**: move along the arc in steps ≤ 2 cm, re-checking. Knob: grasp from above and
  turn with `yaw` (absolute) in steps ≤ 0.5 rad.
- **Push**: closed gripper ~1 cm above the table, start 3 cm behind the object, move through its
  centre toward the goal in one straight line, then lift.

## 6. When something goes wrong
- Knocked over: re-`scan` and re-plan for the new pose (lying → yaw across the body). Righting a
  tipped mug is very expensive.
- Stuck in the open gripper: lower it to touch the destination, then move sideways along the
  finger-free direction while lifting.
- Disappeared: compare a fresh `scan` with the earlier one; look off the table edges.
- Finish cheap, safe subtasks before a risky recovery. Keep ≥ 40 steps for the last placement
  (check `robot.state()["steps_left"]`); spend ≤ ~10% of the budget on exploration.
- If the target is not on the table in the first frames, note it and stop.
