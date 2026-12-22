# Harness: tabletop manipulation with a Panda (one live episode, no reset)

Read this once, then act. Budget steps carefully: a clean pick+place costs 100-160 steps;
one knocked-over object plus recovery can eat the whole episode.

## 0. Frames and conventions (measured, reliable)
- World frame, metres, z up. The agentview camera usually sits at +x looking toward -x:
  **image right = world +y, image left = -y, image bottom = +x (near the camera)**. Check with
  `world_to_pixel` once. "Left/right" in an instruction normally means image left/right (-y/+y);
  "east when facing north" = right = +y.
- Fingers open along world y at yaw 0. At yaw ψ the closing direction is (-sin ψ, cos ψ).
  Max opening ≈ 7.8 cm. Opening after close: ≈ 0 → missed; > 4 mm → holding something.
- `eef_pos` = point between the fingertips. Fingers are ~4.5 cm long: the eef must stay above
  (object top − 4.5 cm) or the hand lands on the object top and knocks/ejects it.
- Wrist camera is ~5.5 cm toward +x of the eef and ~9 cm above it: the object directly under the
  gripper is at the bottom-centre of the wrist image, not the centre. Use its depth+calib, not pixel centres.
- The arm links are not drawn in the agentview; the gripper/hand may be. Agentview RGB can show
  ghosts; trust depth point clouds. Images may be foggy/noisy/dim; depth is still good.
- `robot.observe()` is free. `step_raw` may be unavailable on the real robot: don't rely on it.
- Always pass `tol≈0.01` and a `max_steps` cap to `move_to` (the default tol wastes steps).
  `reached=False` a few mm short of a target near contact is normal.

## 1. Skills (import in your scripts)
```python
from library.skills.perception import scan, measure, describe, points, cloud
from library.skills.manip import pick, place, go, travel, lift_to, open_ok
```
- `scan(robot, xlim, ylim)` → list of blobs standing above the main surface in that box (both cameras'
  depth, gripper removed). Each blob: `centre [x,y]`, `top_z`, `support_z` (surface it stands on),
  `height`, `length`/`width` (along/across its major axis), `x_extent`, `y_extent`, `grasp_yaw`.
  Touching objects merge into one blob (`measure` re-splits at half height when a blob is larger
  than `radius`; you can also pass `min_height=`). Use it first to get every object's position and size.
- **Flat things (plate, tray) next to a taller one**: `measure` at the plate's xy now removes the
  taller neighbour and returns the plate (`[low part ...]` in the printout). If it still returns the
  wrong object, pass `exclude=[((x, y), r)]` to drop the neighbour's disc.
- **Read every printout**: if a measured `h`/`len` differs a lot from what you measured before for the
  same thing (e.g. a "basket" with h=0.07 instead of 0.15), you measured a different object (the can
  inside it). Don't aim with it.
- `measure(robot, xy, radius)` → the blob at/near xy (None if none). `z_max=` ignores points above a
  height (e.g. the object you hold); `support=` forces the surface height.
- `pick(robot, xy, grasp_z=None, yaw="auto", offset=(0,0), radius=0.07)`: measures, opens, goes
  above, hovers 8 cm above the top, **waits and re-measures (the object may have moved)**, corrects,
  descends, closes, lifts, and returns `hold` = {held, opening, grasp, centre, bottom_below_eef, object}.
  Default grasp height: mid-height but never below top − 4.5 cm (tall bottles are taken near the neck).
  `yaw="auto"` turns the fingers across the narrow side of elongated objects; round ones keep yaw.
- `place(robot, xy, surface_z, hold, clearance=0.015, remeasure_radius=None, z_travel=None, dest=None)`
  (pass `dest=` the destination's measure() dict so the re-measure is not fooled by low neighbours):
  carries (up first, then across), hovers, **re-measures the destination and follows it if it moved**
  (automatic when `dest=` is given; a re-measure much smaller than `dest` is rejected), lowers so the object's bottom is `clearance` above `surface_z`, opens, retreats up.
  It keeps the grasp-to-centre offset, so the object's centre (not the eef) lands on `xy`.
- Each skill prints what it measured; read the output. Check `hold["held"]` before moving on.

**Destinations move during the episode** (plates/baskets/bowls shift 3-6 cm, often while the gripper
is busy with the pick). All 4 placement failures of the last version placed at a destination measured
*before* the pick and never re-checked. So: measure the destination **after** the pick, in the same
script as `place`, and always pass `dest=d`. Use `pick`/`place`, not hand-written `go()` sequences:
the hover re-measure is what catches moved objects.

Typical script (pick + place ≈ 120-170 steps):
```python
from library.skills.perception import measure, describe
from library.skills.manip import pick, place
h = pick(robot, (tx, ty))
if h["held"]:
    zb = robot.state()["eef_pos"][2] - h["bottom_below_eef"]     # held object's bottom
    d = measure(robot, (dx, dy), 0.08, z_max=zb - 0.01); print("dest", describe(d))
    place(robot, d["centre"], d["top_z"] + 0.01, h, dest=d)
print(robot.state())
```
Python variables do not survive between scripts: print `hold` and paste the numbers into the next
script (or save it to `real/notes.json`).

## 2. Phase plan
1. **Identify** (no steps): read the instruction; list candidate objects; crop/zoom both cameras;
   readable label text decides. Compare `frames/*_t0..t2` for things that move/fall before you act.
   Run one script that only calls `scan` over the whole table (e.g. x −0.45..0.25, y −0.45..0.45)
   and print every blob; match blobs to what you see by projecting their centres (`world_to_pixel`).
   If the agentview does not show the workspace, move the gripper up (z ≈ table+0.45) for a wrist overview.
2. **Plan** each object: grasp type (below), destination point, release height, carry height.
   For multi-object tasks plan all drop spots first (side by side inside a container, ≥ radius+2 cm
   from its walls) and do the cheap/safe subtask first.
3. **Pick** with `pick`. If `held` is False: the object may have moved — `measure` again around it
   from where you are (free) and retry once; don't repeat the same numbers.
4. **Place** with `place(..., dest=d)`, d measured right after the pick (it re-measures at the hover).
5. **Verify** from fresh frames (free): `measure` the destination **again from scratch** (it may have
   moved; never compare against an earlier estimate) and the object; look at both images. The object's
   centre should be within ~3 cm of the destination's centre (inside a container: inside its walls,
   below its rim) and upright. A bowl/mug resting on a plate's rim, tilted, is a failure: regrasp and
   re-place while steps remain. The goal counts at any step, so once it holds, retreat up and stop.

## 3. Grasp types (by measured width = across the narrow side)
- **width ≤ 7 cm** (cans, boxes, cartons, bottles): straight-down grasp centred, `pick(robot, xy)`.
  Lying cylinders/boxes: `yaw="auto"` puts the fingers across the body; grasp z = top − radius.
  Tall cartons slip at mid-height under fast lateral motion: grasp lower (deeper), lift, check.
- **Tall object (height > 12 cm, bottle)**: the default grasps 4.5 cm below the top (neck/shoulder).
  Never let the eef go below top − 4.5 cm. Carry high enough that its bottom clears everything.
- **Wider than 7.5 cm, with a rim (bowl, mug, cup)**: pinch the wall. Use yaw 0 (fingers along y)
  and `offset=(0, ±(r − 0.008))` where r = width/2, so the two fingers straddle the wall at the ±y
  edge; `grasp_z = top − 0.025` for a bowl, `top − 0.035` for a mug. Choose the side away from
  handles and neighbours. The object then hangs off-centre (and tilted); `place` keeps the offset.
- **Mugs/cups held by one wall tip over easily** (3 of 4 mug failures in earlier runs): release LOW
  (`clearance=0.005`), exactly over the destination centre, after the hover re-measure; never over a
  rim/edge. Open, `wait`, then lift straight up. If the handle points along ±x, grasping the handle
  (fingers across it) keeps the mug upright instead.
- A wide cylinder must never be squeezed across its diameter above its equator: it wedges in
  the fingers and will not drop.

## 4. Destinations
- **Measure destination centres from depth (`measure`), not from agentview edge pixels**: earlier runs
  were off by 6 cm on plates seen at the image edge. If the destination is cut off by the image edge or
  poorly seen, move the gripper above it (hover ~25 cm) and `measure` with the wrist camera.
- Plate/tray/board: `surface_z = d["top_z"]` (the rim) is fine; aim at its centre.
- Basket/box/bin (container): `surface_z = rim top + 0.01`; aim ≥ (object radius + 2 cm) inside its
  walls; the object's bottom must clear the rim on the way in (`z_travel` ≥ rim + bottom_below_eef + 5 cm).
  Releasing 1-3 cm above the rim is safe; going lower drags the basket.
- "On top of" a cabinet/shelf: `surface_z` = that top; check the path clears taller things behind it.
- Holder/rack: look at its geometry first (slots, slats, slope). **An upright bottle released on a
  sloped/slatted rack slides off** (a failure in the last version: released upright 4 cm above a 28°
  slope, it fell to the table and the regrasp ran out of budget). A rack that holds bottles lying down
  needs the bottle lying, its axis along the grooves: if it is upright, first lay it down on the
  table (release it low, tilted, or let it tip), then grasp it lying, across the body (`yaw` across its
  axis, grasp z = top − radius), carry it with the axis along the grooves and release just above the
  highest rack point under it.
- **Second object into the same container**: reuse the container's first measurement (rim `top_z`,
  extents) and only follow its shift; plan the two drop spots on opposite halves (e.g. ±3.5 cm along
  its long axis from its centre), never on the first object.
- "Next to / left of / right of X": put it ~ (half sizes of both + 3 cm) from X's centre in that
  direction, on the table (`surface_z = table`), not touching X.
- After each placement re-`measure` the destination: placing can push it (baskets slide).

## 5. Other task types (no dedicated skill; compose with `go`)
- **Drawer**: find the handle (blob on the front face). Approach in front of it at handle height,
  close on the handle (yaw so fingers close vertically is impossible: grip the handle bar from above
  or hook behind it), then pull straight out along the drawer axis in 2-3 cm `go` steps; closing =
  push the front face with the closed gripper.
- **Door / knob / lever**: move along an arc in small steps (≤ 2 cm), re-checking the frames. For a
  knob, grasp from above and use `yaw` to turn it (yaw is an absolute angle; turn in steps ≤ 0.5 rad).
- **Push**: closed gripper, ~1 cm above the table, start 3 cm behind the object on the far side,
  move through its centre toward the goal in one straight line, then lift.
- **Stack**: `surface_z = lower object's top_z`; release with clearance 0.005-0.01 over its centre.

## 6. When something goes wrong
- Object knocked over: re-`scan`, re-plan the grasp for its new pose (lying → yaw across the body).
  Righting a tipped mug with a parallel gripper is very expensive; prefer not to knock it over.
- Object stuck in the open gripper: move above the destination, lower it to touch, then move the
  gripper sideways along the finger-free direction while lifting.
- Object disappeared: compare a fresh `scan` against your earlier one; look off the table edges.
- Before risky recovery, finish any other subtask that is still cheap and safe.
- Keep ≥ 40 steps for the last placement; check `robot.state()["steps_left"]` each script.
- Don't spend steps on exploration (wrist overviews, high lifts) beyond ~10% of the budget.
- A tall object grasped at the neck (opening < 2 cm) can slip on fast long moves; keep `z_travel`
  just high enough to clear obstacles (bottom + 5 cm), not higher.
- If the target is not on the table at all in the first frames (fell off, out of reach), say so in
  your notes and stop rather than spending the budget searching.
