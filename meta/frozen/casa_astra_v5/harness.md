# Harness: kitchen manipulation with a Panda (one live episode, no reset)

Read this once, then act. Budget for the entire route, release and exit, not just the grasp.
Use the first transfer's actual cost to budget the rest; constrained reaches can exceed 200 steps.
Treat `reached=False`, `retreated=False` or changed grip as unfinished work. Stop the script's
dependent motions, inspect, then recover; a plausible final image does not override a failed exit.

## 0. Frames and conventions (measured, reliable)
- World frame, metres, z up. Infer image directions with calibration and `world_to_pixel`;
  cameras may ride on the base. Re-observe after every base move or contact-induced displacement.
- Read the episode's API conventions. When quaternion state is available, use `closing_axis` and
  `approach_axis` for actual finger directions; commanded yaw alone does not establish a grasp pose.
  Max opening ≈ 7.8 cm. Nonzero opening is only contact evidence: verify the target follows a short
  lift/pull in fresh images. An empty gripper or contact with a fixture can give a misleading width.
- `eef_pos` = point between the fingertips. Fingers are ~4.5 cm long: keep the eef above
  (object top − 4.5 cm) or the hand lands on the top and knocks the object over.
- Use each frame's depth and calibration; arm links and overhead fixtures can contaminate clouds.
  Measure a local support height and bound the target's height before fitting or grasping.
- `robot.observe()` is free. `move_to(yaw=None)` keeps a tilt. `tilt_to` and `front_grasp` accept
  `raw_frame="base"` when the live API says raw rotations are base-relative (requires `base_yaw`);
  otherwise use `"world"`. Rotate in free space; pass `grip=1` to `tilt_to` when carrying.
- **Cost**: `move_to` ≈ 1 step per cm (often more with a load), open/close ≈ 8-15 each, `pick` ≈ 60-110.
  A 220-step budget allows one pick, one carry, one release. Always pass `tol≈0.01` and a `max_steps`
  cap: a stalled `move_to` burns its allowance. `go` counts state-before/state-after differences
  (API result counts may be cumulative), includes its yaw setup in the cap, and stops on no progress.
  Check `reached` and the actual pose; failure to reach does not establish support or an end stop.

## 1. Skills
```python
from library.skills.perception import scan, measure, measure_round, describe, points, cloud
from library.skills.manip import pick, place, go, travel, lift_to, open_ok, pinch_side, path_top
from library.skills.articulated import front_grasp, pull, tilt_to, approach_axis, closing_axis
from library.skills.articulated import orient_to
from library.skills.manip import release_and_retreat
from library.skills.manip import carry
from library.skills.articulated import follow_arc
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
  Check `held` and images: it now requires contact width AND clearance lift. `contact=True` with
  `lifted=False` means retain the grasp and plan a confined-space exit, not another pick.
  With `offset="auto"` the wall is chosen once, at the
  first measure (re-choosing at the hover flipped walls, swept the hand across and knocked a mug over).
  After the lift it measures how low the held object really hangs (`pick: held object hangs ...`):
  a wall-pinched object slips and tilts 2.5-4 cm lower than at the grasp; `bottom_below_eef` is then
  the measured value, so `place` releases at the right height and carries high enough.
- In a layered workspace pass `support=measured_support, z_max=measured_top+small_margin, cams=...`
  to `pick`; these bounds apply to the first measurement and hover remeasurement. Keep the cap below
  the next layer but above the whole target. A merged or hidden target needs a manual measured grasp.
- `place(robot, xy, surface_z, hold, clearance=0.015, z_travel=None, dest=None)`: carries (up first,
  then across), hovers, **re-measures `dest` and follows it if it moved** (a `measure_round` dict is
  re-fitted as a circle), lowers until the object's bottom is `clearance` above `surface_z`, opens,
  retreats up. It keeps the grasp-to-centre offset, so the object's centre lands on `xy`.
  It raises the carry height itself when the held object's swept footprint passes something taller
  (`path_top`; the arm is not counted). If a printed `obstacle top` is far above everything you
  scanned, pass `z_travel` = tallest thing on the way +
  `bottom_below_eef` + 4 cm.
- `place` prints **CARRY STALLED** and returns without descending after an incomplete carry:
  inspect for collision, reach limits or an insufficient step cap before choosing a different route.
- `carry(robot, [xyz1, xyz2], hold)` follows a measured free route, checking width and orientation
  every three steps. It does NOT add a clearance lift. `place` uses it for carry and lowering.
  A width change > max(3 mm, 25%) or orientation drift > 20° stops motion with the hand closed;
  these are warning thresholds, not grasp verification. Inspect immediately, support and regrasp
  a slipping load if feasible. Never continue a route just because the hand reached its position.
  `pick` stores the reference opening and quaternion in `hold`; preserve them between scripts.
  After an intentional rotation or base turn, visually verify retention, re-measure hanging offset,
  bottom and footprint, then update these references. Do not erase a warning by blindly resampling.
  `carry` reserves 70 steps by default; increase `reserve` for a longer remaining route.
  `place` requires intentional rotation to happen beforehand, with updated load geometry.
- `place` uses `release_and_retreat`: opens for at least 10 steps, settles, checks opening near
  the full span, then withdraws. Check `opened` AND `retreated`; neither proves object stability.
  Its default exit is 20 cm upward. Under an overhang or at a reach limit, pass
  `retreat_waypoints=[xyz1, xyz2, ...]` through a measured free corridor instead. Each is absolute
  world xyz; a failed segment stops the exit. Use the same helper after a manual placement.
  If opening stays narrow, inspect for trapping while stationary. Do not lift a partly open hand.
- `travel` stops before moving sideways if its clearance lift fails. Do not bypass this guard;
  an overhead obstruction or reach limit calls for a measured side exit and a different route.
- For a bounded support, pass `support_bounds=((xmin,xmax),(ymin,ymax))` and the held footprint's
  `half_extent=(hx,hy)` to `place`. It refuses release unless the actual centre and footprint fit
  with 1.5 cm margin. Measure a rectangle wholly inside the support; for irregular openings use an
  inscribed rectangle. Re-measure after displacement. Occluded support is unknown, not empty space.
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
    if d is not None:  # first validate its height, size and centre against the intended destination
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
   Scan local, visually measured bounds with explicit support and height limits; match blobs with
   `world_to_pixel`. Use alternate cameras for occlusion before moving the arm for a better view.
   For instructions covering all items of a kind, inspect the other visible supports and occluded
   regions before treating the inventory as complete.
2. **Plan** each object: grasp type, destination point, release height, carry height.
   Multi-object: locate every destination and access opening before picking. Open required access
   while the hand is empty. Plan an exit from each confined space and the route between supports.
3. **Pick**. If `held` is False and there is no contact, re-measure and retry once with changed numbers.
4. **Place** with `dest=d`, d measured right after the pick.
5. **Verify** from fresh frames: `measure` the destination again from scratch and the object. Its
   centre should be within ~3 cm of the destination's centre (in a container: inside its walls,
   below its rim) and upright. Resting tilted on a rim is a failure: regrasp while steps remain.
   Release, settle, then move the hand clearly away and re-check. If an upward retreat is blocked,
   use a measured free lateral retreat; an open hand still near the target may not complete the task.
   Inspect after withdrawal AND a short wait: an object rising with the open hand is still trapped,
   and an airborne object over the support has not settled. Return it to support before untrapping.
   Reserve 60-80 steps for final lowering, full opening, settling and a reachable exit; do not spend
   this reserve on another orientation retry. Keep withdrawing if the hand still obscures the result.
   If the upward exit stalls, keep the fingers open and plan a lateral corridor back toward a
   previously reached free pose, avoiding rims and overhangs. Execute that route with `go`,
   inspect again, and park the hand outside the handled area's footprint. Do not end an episode
   with an incomplete exit merely because the object stayed behind after a short vertical lift.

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
- Recessed supports: plan insertion below the upper layer, with the full carried footprint behind
  the front edge before releasing. A point at support height does not prove support under the load.
  Do not interpret a blocked descent as resting contact; retain the grasp and change approach.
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
  g = front_grasp(robot, handle_xyz, out_dir, raw_frame=raw_frame)  # frame from the live API
  if g["held"]: pull(robot, out_dir)             # pulls up to 17 cm, stops at the end stop
  robot.open_gripper(steps=8)                    # then back off along out_dir and go up
  ```
  `front_grasp(..., bar_axis=measured_direction)` also accepts a vertical or slanted bar; the default
  is horizontal. It aligns both finger axes, with closing perpendicular to the bar and approach.
  It refuses to close after failed approach, tilt or pose drift. Check its printed `error` (< 5°)
  and actual closing axis across the bar. Measure the bar from depth slices
  of `points` (it sits ~1.5-3 cm out from the face). **Open or close fully, to the end stop**: part-way
  can count as not open. Close = push the front back with the closed gripper along -out_dir until it
  stops. The moving drawer pushes neighbours standing next to it.
- **Out of a container/drawer/shelf**: lift straight up until the object's bottom clears the walls
  + 3 cm, then move across.
- **Hinged parts**: after a visually verified grasp, use
  `follow_arc(robot, pivot_xyz, hinge_axis, signed_angle, raw_frame=raw_frame)`.
  Supply a measured world hinge line; angle is relative to the current grasp, right-hand rule about
  the axis. Start with a short 0.15–0.25 rad segment and inspect the part before continuing.
  It rotates BOTH finger axes with the arc, retains the initial grasp offset, and stops on changed
  width, position or orientation failure. Translating around an arc with fixed hand orientation
  twists the grip off the bar. `hand_angle` reports hand travel, never fixture travel or an end stop.
  For a pivot too close to the grasp for an arc, use a measured orientation change in small steps.
- Verify that the intended moving part changed, not an adjacent part. After slip, re-measure the
  handle and hinge; continuing the old arc can collide. Arm stall alone is not a fixture end stop.
- Establish current articulation before contact: locate the fixed frame, hinge and moving panel
  in multiple views. A handle projecting into the aisle may already be on an open panel.
  Keep the base, arm and carried footprint outside its swept area; re-check access after passing it.
- `orient_to(robot, approach, closing, raw_frame=..., grip=...)` controls both world finger axes;
  `tilt_to` controls only their pointing direction and leaves roll unconstrained. Use full orientation
  when fitting a narrow bar or slot. Quaternion state is required. Rotate in free space, check
  `reached`, then re-check both axes after translation. For a held load pass `grip=1` and signed
  axes; never reset orientation by commanding yaw on a tilted loaded hand near a fixture.
- **Push**: closed gripper ~1 cm above the table, start 3 cm behind the object, move through its
  centre toward the goal in one straight line, then lift.

## 6. When something goes wrong
- Knocked over: re-`scan` and re-plan for the new pose (lying → yaw across the body). Righting a
  tipped mug is very expensive.
- Stuck in the open gripper: lower it to touch the destination, then move sideways along the
  finger-free direction while lifting.
- Disappeared: compare a fresh `scan` with the earlier one; look off the table edges.
- Finish cheap, safe subtasks before a risky recovery. Keep ≥ 70 steps for the last placement
  (check `robot.state()["steps_left"]`); spend ≤ ~10% of the budget on exploration.
- A target absent from the initial views may be above, below, inside or around a corner. Inspect
  alternate views and discover access; do not equate absence from the current image with completion.
- If the episode exposes mobile-base controls, retract clear of fixtures before driving or turning.
  Separate loaded withdrawal, base travel and insertion into different scripts. Verify the load
  after withdrawal BEFORE driving; a successful short lift does not establish transport retention.
  Break long loaded turns into short increments with fresh grip and camera checks.
  A blocked retraction means the load is not ready for travel. Back away from a counter to create
  elbow room before large rotations; repeated near-straight-arm reaches rarely fix themselves.
  After one changed retry fails, change the approach or base pose rather than spending the budget
  on the same joint-limit posture. Preserve enough steps for release, retreat and final verification.
