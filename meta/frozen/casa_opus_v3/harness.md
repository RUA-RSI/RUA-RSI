# Harness: kitchen manipulation with a Panda on a wheeled base (one live episode, no reset)

Read this once, then act. A clean pick+place costs 100-170 steps; a knocked-over object plus
recovery can eat the episode: get each grasp right the first time. ~40 min: 20-25 scripts.

## A. What "done" means (the benchmark's checks; agents failed with the object already in place)
- **Pick/place: the object in/on the receptacle AND the gripper open and > 0.25 m from the
  object's centre.** A 12 cm lift after release (0.14 m away) failed with the object in place.
  `place()` backs off to 0.32 m; after any manual release call `retreat_from(robot, obj_xyz)`.
- "Next to its counterpart / X": within ~0.10-0.15 m of X in xy, on the same shelf, upright.
- In/on a receptacle: object centre within ~0.7 x the receptacle radius of its centre. A tall thin
  object released high tips over on landing: release it low.
- Open/close: to the end stop (normalized joint ≤ 0.005 for closed, near full travel for open).
- **Navigate to a fixture: the BASE within 0.20 m of the standard pose in front of it and facing
  it within ~10°**: base square to the counter or appliance (wall-mounted: the floor unit under
  it), about 0.20 m from its front face, as episodes start. 0.48 m back failed. Measure the front
  face from depth and drive until the base is that close (the arm need not move).
- Lever with two joints (e.g. a faucet: lift turns it on, the red/blue side swing is temperature):
  if a push stops part-way you hit one joint's limit; probe the other axis with a 1-2 cm move.
- Composite tasks: every sub-goal must hold at the same moment at the end.

## B. Kitchen and base (the scene is NOT a table top)
- Coordinates are the kitchen's world frame (x, y can be several metres). Do not use fixed scan
  boxes: scan a box around the counter area you see, and pass `support=<counter top z>` to
  `scan`/`measure` (otherwise the floor seen past the counter edge can become the "surface").
- Base cameras `agentview`, `agentview_center`, `agentview_right` ride on the base; the arm hides
  parts of them: check all three, including the top rows (an object stood in a second open cabinet).
- **Survey before acting**: find every target AND every destination (cabinet, fridge, sink,
  container) before the first pick, turning the base if needed (≈ 40 steps per 90°). Carrying an
  object while searching for its destination cost two episodes. Many tasks start with the needed
  door or drawer already open: look for it (back the base up to see a whole appliance) before
  trying to open anything. If a fixture moves < 1 cm after two tries, question whether it is the
  right one. Check the instruction's categories and counts against what you found.
- **Driving**: `drive(robot, forward, left, turn)` tucks the hand back over the base, levels it, then drives and
  turns as separate moves, and warns if the grip opening dropped. **Never drive or turn holding an
  object with the arm out**: a 1.7 m drive with the arm extended shook a round object out, and a
  combined drive+turn swung a held container into an open door; both ended on the floor. Reach
  0.3-0.9 m in front of the base; plan with `world_to_base_xy(robot, target_xy)`. Re-measure after.
- **The floor is out of reach** (the arm stops at about z 0.35): a dropped object is lost. Do not
  spend steps on it; finish the other sub-goals.
- **Budget**: base 3 cm/step, turn 0.02-0.06 rad/step, pick 60-110, place 50-90, `move_to` ≈ 1 step/cm.
  Before the first pick add up the trips; if they do not fit, carry fewer trips (e.g. move the
  container close to the objects first). Keep ≥ 90 steps (`steps_left`) for the last pick+place+retreat.
- **Under a shelf or cabinet overhang** the wrist hits the shelf on a top-down approach: back the
  base off or approach lower; never pinch an object's mouth from inside under an overhang. After
  releasing inside a shelf/cabinet, back out along the way you came in (horizontally) BEFORE going
  up or sideways: a sideways pull right after opening dragged the object off the shelf.

## 0. Frames and conventions (measured, reliable)
- World frame, metres, z up. Cameras face the base's forward direction: image right = base right.
  Check directions with `world_to_pixel` once. "Left/right" in an instruction = image left/right.
- Fingers open along the base's left-right axis by default (along world y only when base_yaw = 0);
  at absolute yaw ψ (move_to's yaw) the closing direction is (-sin ψ, cos ψ). Yaw ψ and
  ψ+π grip identically. Max opening ≈ 7.8 cm. Opening after close: 1-1.5 mm = missed; > 2.5 mm =
  holding (a thin bowl wall reads 3.2-3.6 mm; re-grasping it as a "miss" wasted 40 steps).
- `eef_pos` = point between the fingertips. Fingers are ~4.5 cm long: keep the eef above
  (object top − 4.5 cm) or the hand lands on the top and knocks the object over.
- Wrist camera: ~9 cm above the eef (the object under the gripper is at the bottom-centre of its
  image). Use depth+calib, not pixel centres. RGB can be foggy/noisy/dim; depth is still good.
- `robot.observe()` is free. **`step_raw` takes BASE-frame values** (x forward, y left);
  `tilt_to(robot, world_axis)` converts for you (`tilt_to(robot, [0,0,-1])` levels the hand) and
  keeps the gripper as it is (`grip=1.0` forces closed). `move_to` drifts back toward pointing down;
  re-check the tilt after it. A hand tilted > 8° cannot descend into a pick: level it first.
- Always pass `tol≈0.01` and a `max_steps` cap: a stalled `move_to` burns all its `max_steps`. `go`
  stops when two 10-step chunks gain < 3 mm (prints `go: stopped`); near the reach limit or with a
  tilted hand it is often just slow: check `eef_pos`, then retry or use `move_to` with more steps.

## 1. Skills
```python
from library.skills.perception import scan, measure, measure_round, describe, points, cloud
from library.skills.manip import pick, place, go, travel, open_ok
from library.skills.articulated import front_grasp, pull, tilt_to, approach_axis
from library.skills.mobile import drive, tuck, retreat_from, world_to_base_xy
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
  Check the printed `circle r=`; "circle fit failed" = judge by eye.
- **Read every printout**: a measured `h`/`len` very different from before for the same thing means
  you measured a different object. Don't aim with it.
- `pick(robot, xy, grasp_z=None, yaw="auto", offset=(0,0), radius=0.07)`: measures, opens, hovers 8 cm
  above the top, **waits and re-measures (the object may have moved; points above the hand are
  ignored)**, corrects, descends, closes, lifts. Returns `hold` = {held, opening, grasp, centre,
  bottom_below_eef, object}. Default grasp: mid-height but never below top − 4.5 cm.
  `yaw="auto"` turns the fingers across the narrow side of elongated objects; round ones keep yaw.
  Check the printed grasp z and `hold["held"]`.
- `place(robot, xy, surface_z, hold, clearance=0.015, z_travel=None, dest=None)`: carries (up first,
  then across), hovers, **re-measures `dest` and follows it if it moved** (a `measure_round` dict is
  re-fitted as a circle), lowers until the object's bottom is `clearance` above `surface_z`, opens,
  retreats up, then (`far=0.32`) back toward the base until the gripper is 0.32 m from the object
  (prints `retreat_from: ...`). It keeps the grasp-to-centre offset, so the object's centre lands on `xy`.
  It carries at the current height (≥ 9 cm above the release height): when something taller is on
  the way, pass `z_travel` = tallest thing on the way + `bottom_below_eef` + 4 cm (a wall-pinched
  object hangs tilted, 2-4 cm lower than at the grasp).
- `place` prints **CARRY STALLED** and returns without descending when the carry stops > 3 cm short.
  On long diagonal reaches this is often just a slow arm (a successful run finished with two short
  `go` legs); otherwise the held object or the 20 cm-wide hand drags on something. Look at the images.
- **Tall obstacle (cabinet, shelf, box > 10 cm) beside or across the carry line**: prefer an
  L-shaped route on the free side (away from it, across past it, then over the destination) as
  separate `go` legs, and `place(..., z_travel=...)` for the last leg. Plan it before the pick.
- `pick`/`place` print **BLOCKED** and return (no close / no release) when the descent stalls > 2 cm
  short or drifts > 1.5 cm: something is in the way. Change side, yaw, offset or height before
  retrying; closing/opening after a stall knocked over and wedged objects in earlier runs.
- `go(..., yaw=...)` turns in place first when the yaw changes > 0.3 rad.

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
1. **Identify** (no steps): read the instruction; crop/zoom the cameras; readable label text decides.
   For "the X on/next to Y", identify Y first by its own kind and shape, then X by it (a look-alike
   on the wrong support was picked once). One `scan` over the counter region in reach (pass
   `support=`); match blobs to the image with `world_to_pixel`. If the cameras miss part of the
   workspace, raise the gripper (counter+0.45) for a wrist overview, or survey with the base (B).
2. **Plan** each object: grasp type, destination point, release height, carry height; all drop spots
   first, the cheap/safe subtask first.
3. **Pick**. If `held` is False, `measure` again (free) and retry once with changed numbers.
4. **Place** with `dest=d`, d measured right after the pick.
5. **Verify** from fresh frames: the object's centre within ~3 cm of the destination's centre (in a
   container: inside its walls, below its rim) and upright; tilted on a rim is a failure. Once it
   holds, `retreat_from` (> 0.25 m) and stop.

## 3. Grasp types (by measured width = across the narrow side)
- **≤ 7 cm** (cans, boxes, bottles): straight down, centred. Lying cylinders/boxes: `yaw="auto"`,
  grasp z = top − radius. Tall cartons slip at mid-height under fast moves: grasp deeper.
- **Tall (> 12 cm, bottle)**: grasped 4.5 cm below the top. Carry just high enough that its bottom
  clears everything (+5 cm); a neck grasp slips on fast long high moves.
- **Wider than 7.5 cm, with a rim (bowl, mug, pot)**: pinch one wall: `pick(robot, xy, yaw=0,
  offset=(0, ±(r − 0.012)), grasp_z=top − 0.033)` (or yaw π/2 with an x offset), on the side where
  the 20 cm-wide hand clears every neighbour, away from a handle. It then hangs off-centre and tilted
  (`place` keeps the offset) and tips easily: release LOW (`clearance=0.005`) over the centre.
- Never squeeze a wide cylinder across its diameter above its equator: it wedges in the fingers.

## 4. Destinations
- Measure centres from depth, not agentview edge pixels (6 cm off at the image edge). If the
  destination is cut off or hidden by the arm, hover ~25 cm above it and measure with the wrist camera.
- Plate/tray/board: `surface_z = d["top_z"]`, aim at its centre. Stack: the lower object's `top_z`,
  clearance 0.005-0.01. "On top of" a cabinet/shelf: `surface_z` = that top.
- Container (basket/box/bin): `surface_z = rim top + 0.01`; aim ≥ (object radius + 2 cm) inside its
  walls; release 1-3 cm above the rim (lower drags it). A second object: reuse the first rim
  measurement, follow only its shift, and drop on the opposite half, never on the first object.
- Slot/compartment/rack: compare the held footprint plus ~1 cm per finger with the opening and
  look at its geometry first (a sloped/slatted rack lets an upright object slide off).
- "Next to / left of X": (half sizes of both + 3 cm) from X's centre that way, on the table.

## 5. Articulated and other actions
- **Drawer / handle on a vertical face**: grasp from the front: `g = front_grasp(robot, handle_xyz,
  out_dir)` (out_dir: horizontal unit vector OUT of the face), `if g["held"]: pull(robot, out_dir)`
  (up to 17 cm, stops at the end stop), then open, back off along out_dir and go up. Check its
  printed `error` (< 5°) and `closing axis` (|z| > 0.8); the bar sits ~1.5-3 cm out from the face. **Open or close fully, to the end stop**: part-way
  can count as not open. Close = push the front back with the closed gripper along -out_dir until it
  stops. The moving drawer pushes neighbours standing next to it.
- **Out of a container/drawer/shelf**: lift straight up until the object's bottom clears the walls
  + 3 cm, then move across.
- **Door / knob / lever**: move along the arc in steps ≤ 2 cm, re-checking. Knob: grasp from above and
  turn with `yaw` (absolute) in steps ≤ 0.5 rad. Low tilted reaches (a door hinged at the bottom)
  hit joint limits when the base is close: back the base off 0.2-0.3 m first. Close a door by
  pushing its face below the lip until blocked, then retreat straight back along the push normal
  before lifting (lifting while hooked dragged it open again); verify flushness with depth after
  letting go.
- **Push**: closed gripper ~1 cm above the table, start 3 cm behind the object, move through its
  centre toward the goal in one straight line, then lift.

## 6. When something goes wrong
- Knocked over: re-`scan` and re-plan for the new pose (lying → yaw across the body).
- Stuck in the open gripper: press it onto the destination, then move along the finger-free
  direction while lifting.
- Finish cheap, safe subtasks before a risky recovery. Searching while holding something is not ok.
- Before you stop: re-check every sub-goal of section A from fresh frames, and the gripper > 0.25 m
  from every placed object.
