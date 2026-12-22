# Harness: pen_slots (Franka, real robot)

Read this first. Each phase is a short script. After each one, look at the printed dict **and at both cameras**.
Skills are in `library/skills/`. Base frame: x forward, y to the robot's left, z up, table at z = 0.
`test_plan.py` is these phases chained together. In the world it succeeded on 8 of 8 runs: the t0 layout, plus
1, 2, 4 and 6 loose pens, with perturbed camera and objects. It used 1100-4600 steps (about 600-850 per pen).

## 1. Scene and goal
- **Pen holder.** A black plastic marker tray. Its position is fixed across episodes. **Never push it.** In
  `side_t0.png` it is the black rectangle at u 440-576, v 78-282. A dark-grey eraser block sits at its robot-side end
  (the image top). In the base frame it spans x 0.385-0.600 and y -0.052..0.086, about 3 cm tall (the eraser about 3.5 cm).
  This is good to about ±1 cm (side-camera calibration).
  **The six slots run along base y, so pens lie along y**, which is horizontal in the side image.
  - Slot centre y = 0.017. Slot centre x = **0.461, 0.484, 0.508, 0.531, 0.555, 0.578** (pitch 0.0234, reliable).
  - Slot 0 is next to the eraser. In the side image the slots are the rows at v ≈ 147, 167, 187, 208, 229, 252.
  - Between the slots are black ribs, in two blocks with a gap in the middle (y -0.007..0.038).
  - The slot is only about 0.5-1 cm longer than a pen, so a pen must be centred along y.
  - At t0, slots 0, 2 and 5 held pens (brown, green and blue/purple labels) and slots 1, 3 and 4 were empty.
    **Which slots are empty changes every episode.**
- **Loose pens.** Expo whiteboard markers: about 0.12-0.125 m long and about 1.4 cm thick. Each has a white
  (bluish-white in the camera) barrel, a dark cap, and a coloured label (green, black and so on). They lie flat, centre
  z ≈ 0.007. At t0 there were three: green-cap at (0.465, -0.232), black-cap at (0.632, -0.152) and green-cap at
  (0.524, 0.223). **Their count (= number of empty slots), positions and angles change every episode.** Always
  find them again (Phase C0) and never use the t0 positions. Colours carry no meaning: any pen may go in any empty slot.
- The **yellow tape strips** on the table are not objects. The detector rejects them, because they have no white barrel.
  The **shadow of the arm** at home falls near the image top. The detector rejects shadows too, because they have no
  dark or white pixels.
- **Success:** no loose pen is left on the table. All 6 slots hold a pen pushed down into the slot, lying along y and
  level with its neighbours. The pens already in the holder stay, and the holder does not move. At the end the
  gripper is open and the arm is at home (`robot.go_home()`).

Put these constants at the top of every script. Define `slot_x`, `slot_y` and `box` once in Phase B1 and reuse them:
```python
import math
SIDE_MEASURED = {"pos": [0.82787, -0.00786, 0.64012],
                 "rot": [[0.018428, -0.945408, 0.325369], [0.999826, 0.018407, -0.003143], [-0.003017, 0.32537, 0.945582]]}
HOLDER_BOX = (0.385, 0.600, -0.052, 0.086, 0.03)        # xmin xmax ymin ymax ztop  (nominal)
SLOT_X = [0.461, 0.4844, 0.5078, 0.5312, 0.5546, 0.578]
SLOT_Y = 0.017
```
(If the interpreter keeps no state between scripts, re-define `slot_x`, `slot_y` and `box` from the printed values.)

## 2. Phases

### Phase A: side-camera check (~320 steps)
```python
from library.skills.calib import camera_check
r = camera_check(robot, measured_pose=SIDE_MEASURED)   # 7 points, x 0.55-0.72, z 0.10-0.28, closed gripper; ends at home
print({k: r[k] for k in ("mean_err_px", "mean_offset_px", "n_found", "applied")}, r["refit"] and r["refit"]["rms_px"])
for row in r["per_point"]: print(row)
```
The skill sets the measured pose only if the calib has none. It visits 7 points with the gripper closed. At each point
it finds the bottom of the green fin-rays by differencing against a home image, and subtracts that feature's
per-point pixel offset from the tool point (measured on the station's hand model). If the mean error is above 4 px,
it refits the pose and applies the refit when its rms is below 4 px.
**Check:**
- `n_found` = 7 (at least 5).
- If `mean_err_px` < 4, the camera is fine.
- If it is larger, `applied` is True and the refit rms is < 4 px.
- World numbers: the world renders the measured pose about 39 px off, so this was a hard test. The refit
  brought it to rms 0.5-3.3 px. The real error should be smaller (about 1 cm ≈ 10 px).

**If it fails:**
- **Per-point errors scattered** (one point 15+ px off the others): another green thing was detected at that point,
  for example a green marker cap. Drop that point and refit by hand:
  `robot.fit_camera_pose("side", uvs, xyzs, guess=SIDE_MEASURED)`, using the found uv and xyz values from
  `per_point`. Then call `robot.set_camera_pose("side", fit["pos"], fit["rot"])` if rms < 4.
- **All errors about the same size and direction, and the refit is not applied:** look at one side image with the
  gripper at a point. Judge by eye where the fingertip tips are compared with `robot.world_to_pixel("side", eef_pos)`.
  The per-point offsets `DEFAULT_POINTS[i][3:5]` (8-23 px) come from the world's hand model.
- **`n_found` < 5:** the pads are not detected (lighting). Mark the fingertips in the images by hand and fit.
- Final test of the pose: in Phase B1 the projected slot rows must fall on the rows of the holder.

### Phase B1: holder and slots (~115 steps)
```python
from library.skills.locate import locate_holder, refine_slots_wrist, slot_occupancy
from library.skills.motion import home
h = locate_holder(robot, HOLDER_BOX); print(h)
dx, dy = (h["dx"], h["dy"]) if h["dx"] is not None and abs(h["dx"]) < 0.04 and abs(h["dy"]) < 0.04 else (0.0, 0.0)
slot_x = [x + dx for x in SLOT_X]; slot_y = SLOT_Y + dy
box = (HOLDER_BOX[0]+dx, HOLDER_BOX[1]+dx, HOLDER_BOX[2]+dy, HOLDER_BOX[3]+dy, HOLDER_BOX[4])
w = refine_slots_wrist(robot, slot_x, slot_y); print(w)
if w["consistent"]: slot_x = w["slot_x"]
home(robot); print(slot_x, slot_y, box)
print([robot.world_to_pixel("side", [x, slot_y, 0.022])[:2] for x in slot_x])
print(slot_occupancy(robot, slot_x, slot_y))
```
**Check:**
- `h["dx"]` and `h["dy"]` are small (< 1.5 cm on the real robot; the holder is fixed). They come from the far edge of
  the black blob, after Phase A.
- **The projections of the slot rows** (last-but-one line) must land in the middle of the 6 holder rows in the side
  image: v ≈ 147, 167, 187, 208, 229, 252 if the camera was right, with u around 500. **Do not place any pen before
  this holds.** A grid off by one pitch (2.3 cm ≈ 20 px) puts a pen onto a rib or onto another pen.
- `w`: `consistent` True only if pens in at least 2 different slots fit the grid within 3 mm. Its
  `occupied`/`empty` lists are only a hint, because the wrist misses the slots next to the eraser and the far wall.
  With no pens in the holder, `consistent` is False. That is normal: use the side-only `slot_x`.

**If it fails:**
- The rows are off by a consistent few px: shift `slot_x` by that amount. About 1 px ≈ 1.1 mm in x near the holder.
  You can check with `robot.pixel_to_plane("side", u, v, 0.022)` on the middle of a row.
- `locate_holder` gives dx or dy > 2 cm: an arm shadow or a pen touching the holder distorted the blob. Use dx = dy = 0
  and the projection check.

### Phase C: one pen per round (~600-850 steps per pen)
Run C0, C1 and C2 as one script, or as three. Repeat until C0 shows no loose pen or no empty slot.

**C0. Survey** (0 steps, arm at home):
```python
from library.skills.locate import locate_loose_pens, slot_occupancy, refine_pen_wrist
L = locate_loose_pens(robot, box); S = slot_occupancy(robot, slot_x, slot_y)
for p in L["pens"]: print(p["xy"], round(p["axis"], 2), round(p["length"], 3), p["uv"], p["score"])
print(S)
```
**Check before acting:**
- `L["n"] == len(S["empty"])`.
- `S["unsure"] == []`.
- Every `uv` lies on a pen in the side image.
- `S["fill"]` is about 0 for an empty slot and ≥ 0.35 for an occupied one. A black-labelled pen reads about
  0.35-0.45, because its label is dark: that is still occupied.
- Real t0 frame, checked: `empty` = [1, 3, 4], fills [0.96, 0, 1, 0, 0, 1], and exactly the 3 loose pens were found.
- **Never place into a slot that you have not seen empty (black along its whole length) in the side image.**

**If the numbers disagree:**
- **A pen touching or very near the holder** is cut off by the holder mask. Find it in the image. Get its centre with
  `robot.pixel_to_plane("side", u, v, 0.012)`, and its axis from its two end pixels.
- **Pens at x < 0.36** (under the arm at home) are not searched. Do the same by hand, or move the arm aside
  (`robot.move_to([0.45, 0.35, 0.35])`) and look again.
- **Two touching pens** make one blob that is too long. Find each pen by hand.
- **A slot is unsure:** look at its row and decide by eye. A rib row reads dark, a pen row shows white barrel.

Trust the images over the numbers.

**C1. Close-up and grasp** (pen `p` from C0; any pen, any empty slot):
```python
from library.skills.pen import pick_pen
p = L["pens"][0]
wp = refine_pen_wrist(robot, p["xy"], p["axis"], holder_box=box); print(wp)
if not wp["found"]: wp = refine_pen_wrist(robot, p["xy"], p["axis"], holder_box=box, height=0.30); print(wp)
g = pick_pen(robot, wp["xy"], wp["grasp_yaw"]) if wp["found"] else None; print(g)
```
**Check:**
- `wp["found"]` is True, `length` ≈ 0.125, and `shift_m` < 0.02. In the world the side and wrist estimates agreed
  to 0-7 mm.
- `g["holding"]` is True, and `g["opening_m"]` ≈ `g["opening_at_close_m"]` (world: 0.0113 for a 14 mm pen;
  expect about 0.010-0.014). **An opening that keeps shrinking means the pen is slipping.**
- Wrist image: the pen hangs between the fingers, roughly centred along its length.

**Repairs:**
- **`found` False twice:** do not grasp blind. Look at the wrist image. Re-run C0, because the pen may be the
  phantom of a shadow. If a pen is really there, use the side estimate `p["xy"]` and `p["grasp_yaw"]`.
- **`holding` False:** home, re-run C0 (the pen may have rolled or turned), retry once.
- **`descend` shows `rejected` or `clamped_to_floor`:** use `z_grasp=0.015`.
- **Slipping, or held more than 1.5 cm off-centre along the pen:** put it down on free table (move to z 0.03, open,
  lift). Then go back to C0. An off-centre pen lands on the holder's end wall, because the slot is only about
  0.5-1 cm longer than the pen.

**C2. Place and push** into an empty slot `i` from C0's `S["empty"]`, never into an occupied one:
```python
from library.skills.pen import place_pen_in_slot
from library.skills.motion import home
i = S["empty"][0]
r = place_pen_in_slot(robot, (slot_x[i], slot_y)); print(r)
home(robot); print(slot_occupancy(robot, slot_x, slot_y))
```
The skill carries the pen at z 0.15 with segmented moves and turns it so it lies along y (fingers along x). It lowers
the tool point to z 0.05 and opens there, so the pen drops about 2 cm into the slot. Then it closes the empty gripper
and pushes down at the slot centre to tool z 0.022, lifts, and opens.
**Check:**
- `push_min_z` ≈ 0.023-0.024. In the world the closed fingertips stopped on the seated pen there. A clearly larger
  value (> 0.03) means the pen rests on a rib or wall, not in the slot.
- Slot i now reads occupied, and the other slots are unchanged.
- Side image: the new pen lies horizontally inside row i, level with its neighbours, and not on the rim or the eraser.

**Repairs:**
- **Pen beside the slot** (between rows or on a rib, but along y and within about 8 mm of the slot centre): close
  the gripper and push again at `(slot_x[i], slot_y)`. Then try once at ±4 mm along x.
- **Pen across the rim, on the eraser, or slanted** (one end high): pick it again as a loose pen with
  `pick_pen(robot, xy, yaw, z_grasp=<its centre height + 0.005>)`. Its centre comes from `pixel_to_plane("side", u, v, 0.03)`.
  Then place it again.
- **Pen in the wrong but empty slot:** that is fine; C0 will see it.
- **Pen not level after the push** (it stands proud of its neighbours): push again with `push_z=0.018`. The station
  stops on contact.

Go back to C0 for the next pen.

### Phase D: finish (~60 steps)
```python
from library.skills.motion import home
st = home(robot); print(st["gripper_opening_m"], st["joints"])
print(slot_occupancy(robot, slot_x, slot_y), locate_loose_pens(robot, box)["n"])
```
**Check:**
- The gripper opening is 0.08 and the joints are at home.
- `occupied` = [0..5] and `empty` = [].
- 0 loose pens remain.
- Side image: 6 pens side by side and level in the tray, and no pen on the table.

## 3. When a check fails (summary)
- **Camera error:** consistent → refit (Phase A). Scattered → drop the bad points. Verify with the slot-row projection.
- **Slot grid off by one pitch:** this cannot be undone safely, because a pen pushed onto a rib or another pen can
  jam. Always do the B1 projection check before the first place, and C0's "slot seen empty" before each place.
- **Detector reports a pen that is not there** (a shadow, a dark patch): the wrist close-up then finds nothing. Skip it,
  re-run C0, and look at the image.
- **Grasp missed twice on the same pen:** grasp 1.5 cm off-centre along its axis, then re-centre it by placing it
  on the table and grasping again.
- **Holder bumped:** re-run B1 at once. If it moved more than 3 mm, the pens already in it may have shifted. Look at
  them, and re-seat any that stand proud by pushing.

## 4. Step budget (12000 total)
| Phase | Steps |
| --- | --- |
| A | ~320 |
| B1 | ~115 |
| C0 | 0 |
| C1+C2 | ~600-850 per pen (6 pens at most: ~4600) |
| D | ~60 |

The world runs used 1100-4600 steps. Stop repairing a single pen after about 1500 steps spent on it, and move on to
the next pen. Always keep 300 steps for Phase D (home with the gripper open is part of success).

## 5. What the world could not tell (check on the real robot)
- **The side camera.** The world rendered the measured pose about 39 px off, which was a good test of the refit. It
  says nothing about the real camera. **Check the Phase A numbers and the B1 row projection first.**
- **The fingertip feature offsets** (`DEFAULT_POINTS`) come from the station's hand model in the world. The real
  fin-rays may differ by a few px. A consistent residual of 2-4 px after the refit is acceptable.
- **Grip on a round pen.** The world pens are square-section boxes. Real fin-ray pads should wrap the pen, but
  **watch `opening_m` after the lift**. The skills already use segmented moves while holding a pen.
- **Holder geometry** is a guess: slot depth, rib height, and how a slot grips a pen ("pushed in"). In the world the
  push stopped at tool z ≈ 0.023. On the real robot, look at the side image after the first push: the new pen must
  be level with its neighbours.
- **Detector thresholds** were checked on the real t0 frame. The pen detector found exactly the 3 loose pens and the
  slot test gave empty [1, 3, 4]. Under other lighting, read `score` (the barrel and cap fractions, both ≥ 0.12) and
  `fill`.
- **Pen grasp height:** `z_grasp` 0.012 was assumed. The pads reach a few mm below the tool point.
