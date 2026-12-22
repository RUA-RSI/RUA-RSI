# Harness: pen_slots (Franka, real robot)

Read this first. Each phase is a short script. After each one, look at the printed dict and at both cameras.
Skills are in `library/skills/`. Base frame: x forward, y to the robot's left, z up, table at z = 0.
`test_plan.py` is these phases chained together. It succeeded in the world in about 2200 steps for 3 pens.

## 1. Scene and goal
- **Pen holder.** Its position is fixed between episodes. Never push it. It is a black marker tray. In `side_t0.png`
  it is the black rectangle at u 440-576, v 78-282, and the robot side (the image top) has a black eraser block.
  In the base frame it spans x 0.385-0.600 and y -0.052..0.086, about 3 cm tall. The absolute position is good to about ±1 cm.
  **The six slots run along base y**, so pens lie along y. Slot centre y = 0.017. Slot centre x =
  **0.461, 0.484, 0.508, 0.531, 0.555, 0.578**. The pitch is 0.0234 and is reliable. Slot 0 is next to the eraser, on the
  robot side. In the side image the slots are the rows at v ≈ 147, 167, 187, 208, 229, 252. At t0 slots 0, 2 and 5 held pens
  (brown, green and blue-purple labels) and slots 1, 3 and 4 were empty. **Which slots are empty changes every episode.**
- **Loose pens.** Expo whiteboard markers: about 0.125 m long and 1.3-1.5 cm in diameter, with a white barrel and a dark
  coloured cap and label (green, black and so on). They lie flat, centre z ≈ 0.007. Their count, positions and angles change
  every episode, so always find them again (Phase B2). Never use the t0 positions. Colours do not matter.
- The yellow tape strips on the table are not objects. The detector rejects them because they are too short.
- **Success:** no loose pen is left on the table. All 6 slots hold a pen that is pushed down, lying along y, with its top
  level with the other pens. The pens that were already in the holder stay in place, and the holder does not move.
  At the end the gripper is open and the arm is at home (`robot.go_home()`).

Put these constants at the top of every script. Define the variables from Phase B1 (`slot_x`, `slot_y`, `box`)
once, and reuse them afterwards:
```python
import math
HOLDER_BOX = (0.385, 0.600, -0.052, 0.086, 0.03)        # xmin xmax ymin ymax ztop  (nominal)
SLOT_X = [0.461, 0.4844, 0.5078, 0.5312, 0.5546, 0.578]
SLOT_Y = 0.017
```

## 2. Phases

### Phase A: side-camera check (~320 steps)
```python
from library.skills.calib import camera_check
r = camera_check(robot)          # 7 points, x 0.55-0.72, z 0.10-0.28, closed gripper, yaw pi/2; ends at home
print({k: r[k] for k in ("mean_err_px", "mean_offset_px", "n_found", "applied")}, r["refit"] and r["refit"]["rms_px"])
for row in r["per_point"]: print(row)
```
The skill finds the bottom of the green fin-rays of the closed fingers by differencing against a home image. It then
subtracts the per-point pixel offset of that feature from the tool point. These offsets were measured on the station's hand model in the world.
**Check:**
- `n_found` ≥ 5.
- If `mean_err_px` < 4, the camera is fine.
- If it is larger, `applied` should be True with refit rms < 4 px. That means the pose was refit and set. In the world the
  side render was off by about 39 px; the refit brought it to rms 0.03-3 px with perturbations.

**If it fails:**
- **Per-point errors scattered** (one point 15+ px off the others): a different green object was detected at that point,
  for example a green marker cap. Drop that point and refit by hand:
  `robot.fit_camera_pose("side", uvs, xyzs, guess=...)`, using the found uv and xyz values from `per_point`.
- **All errors about equal in size and direction, about 10-25 px, and the real fingers look different from the expected
  feature:** the per-point offsets (`DEFAULT_POINTS[i][3:5]`) come from the world's hand model. The real fin-ray's lowest
  green pixel may sit a few px elsewhere. Look at a side image at one point, and judge by eye where the fingertip ends are
  compared with the tool point. Accept a refit only if its rms is < 4 px and the slot rows (Phase B1) then line up.
- **`n_found` < 5:** the pads are not detected (lighting). Look at the image and refit from points you mark by hand.

### Phase B1: holder and slots (~150 steps)
```python
from library.skills.locate import locate_holder, refine_slots_wrist
from library.skills.motion import home
h = locate_holder(robot, HOLDER_BOX); print(h)
dx, dy = (h["dx"], h["dy"]) if h["dx"] is not None and abs(h["dx"]) < 0.04 and abs(h["dy"]) < 0.04 else (0.0, 0.0)
slot_x = [x + dx for x in SLOT_X]; slot_y = SLOT_Y + dy
box = (HOLDER_BOX[0]+dx, HOLDER_BOX[1]+dx, HOLDER_BOX[2]+dy, HOLDER_BOX[3]+dy, HOLDER_BOX[4])
w = refine_slots_wrist(robot, slot_x, slot_y); print(w)
if w["consistent"]: slot_x = w["slot_x"]
home(robot); print(slot_x, slot_y)
```
**Check:**
- `h["dx"]` and `h["dy"]` should be small (< 1.5 cm). They come from the far edge of the holder's black blob, after Phase A.
- In the wrist result: `n_pens` = the number of pens already in the holder, `spread` < 3 mm, `consistent` True, and
  `occupied` matches what you see.
- Sanity check by eye: `robot.world_to_pixel("side", [slot_x[i], slot_y, 0.022])` must land in the middle of row i in the
  side image, for every i.

**If it fails:**
- **`consistent` False:** either a pen in the holder is not seated, or the shift is ambiguous by one slot pitch. Use the
  side-only `slot_x`, then confirm it with the projection check above.
- **No pens in the holder:** the wrist step cannot help. Rely on `locate_holder`.

### Phase B2: loose pens and empty slots (0 steps, arm at home)
```python
from library.skills.locate import locate_loose_pens, slot_occupancy
L = locate_loose_pens(robot, box); S = slot_occupancy(robot, slot_x, slot_y)
for p in L["pens"]: print(p["xy"], round(p["axis"], 2), round(p["length"], 3), p["uv"])
print(S, "wrist empty:", w["empty"])
```
**Check:**
- `L["n"] == len(S["empty"])`.
- `S["unsure"] == []`.
- `S["empty"]` agrees with `w["empty"]` from Phase B1.
- Every `uv` lies on a pen in the side image.

**If the numbers disagree:**
- **Pen near the holder:** a pen touching or very near the holder is cut by the holder mask. Find it in the image and get
  its centre with `robot.pixel_to_plane("side", u, v, 0.012)`. Take its axis from the two end pixels.
- **Pen outside the search area:** pens at x < 0.36 are ignored, because the arm at home is there. Do the same by hand.
- **Two pens touching:** they make one blob that is too long, which is dropped. Find each by hand.
- **A slot is unsure:** look at that row and decide by eye.

Trust the images over the numbers.

### Phase C: one pen at a time (~550 steps per pen)
**C1. Close-up and grasp.**
```python
from library.skills.locate import refine_pen_wrist
from library.skills.pen import pick_pen
p = L["pens"][0]
wp = refine_pen_wrist(robot, p["xy"], p["axis"], holder_box=box); print(wp)
xy, yaw = (wp["xy"], wp["grasp_yaw"]) if wp["found"] else (p["xy"], p["grasp_yaw"])
g = pick_pen(robot, xy, yaw); print(g)
```
**Check:**
- `wp["found"]` is True and `shift_m` < 0.02. In the world the side and wrist estimates agreed to 4-10 mm.
- `g["holding"]` is True, and `g["opening_m"]` ≈ `g["opening_at_close_m"]`. In the world this was 0.011 for a pen 13.6 mm
  across. **An opening that keeps getting smaller means the pen is slipping.**
- Wrist image: the pen is between the fingers, roughly centred along its length.

**Repairs:**
- **`holding` False:** re-run B2, because the pen may have rolled. Then retry once.
- **`descend` shows `rejected` or `clamped_to_floor`:** use `z_grasp=0.015`.
- **Slipping, or held more than 2 cm off-centre:** put the pen down on free table (move to z 0.03, open). Then re-grasp.
  An off-centre pen can hit the holder's end walls, because the slot is only about 1 cm longer than the pen.

**C2. Place and push.** Use an empty slot, and never an occupied one.
```python
from library.skills.pen import place_pen_in_slot
i = S["empty"][0]
r = place_pen_in_slot(robot, (slot_x[i], slot_y)); print(r)
home(robot); S = slot_occupancy(robot, slot_x, slot_y); print(S)
```
The skill carries the pen with gentle segmented moves at z 0.15, turns it so the pen lies along y (yaw 0), and lowers the
tool to z 0.05. It opens the gripper there, closes it empty, and pushes down at the slot centre to tool z 0.022.
**Check:**
- `push_min_z` ≈ 0.026. In the world the closed fingertips stopped on the seated pen's top there.
- Slot i now reads occupied (fill > 0.45), and its neighbours are unchanged.
- Side image: the pen lies along y inside row i, not across two rows and not on the rim.
- A clearly larger `push_min_z` (> 0.03) means the pen is resting on a rib or wall, not in the slot.

**Repairs:**
- **Pen beside the slot:** if it lies between rows or on a rib, but along y and within about 8 mm of the slot centre, close
  the gripper and push again at `(slot_x[i], slot_y)`. Then try once at ±4 mm along x.
- **Pen across the rim or the eraser:** pick it again as a loose pen. Use `pick_pen` with `z_grasp` = its height (centre
  z ≈ from `pixel_to_plane` at z 0.03), then place it again.
- **Pen in the wrong but empty slot:** that is fine. Update `S`.

Repeat C1 and C2 for each loose pen.

### Phase D: finish (~60 steps)
```python
from library.skills.motion import home
print(home(robot)); print(slot_occupancy(robot, slot_x, slot_y), locate_loose_pens(robot, box)["n"])
```
**Check:**
- The gripper opening is 0.08 and the joints are at home.
- All 6 slots are occupied (fill > 0.45).
- 0 loose pens remain.
- Side image: 6 pens side by side and level, and nothing on the table.

## 3. When a check fails (summary)
- **Camera error:** consistent → refit (Phase A). Scattered → drop the bad points.
- **Slot grid off by one pitch:** this cannot be undone safely, because a pen pushed onto a rib can jam. Always run the
  B1 projection check before the first place.
- **Wrist close-up found nothing:** the pen may be under the fingers' image area. Call `refine_pen_wrist(..., height=0.30)`,
  or use the side estimate (good to about 5-10 mm after Phase A).
- **Grasp missed twice on the same pen:** grasp 1.5 cm off-centre along its axis.
- **Holder bumped:** this can happen if a pen hangs low over the wall. Re-run B1 at once. If the holder moved more than
  3 mm, the pens already in it may have shifted too. Look at them, and re-seat any that stand proud.

## 4. Step budget (12000 total)
| Phase | Steps |
| --- | --- |
| A | ~320 |
| B1 | ~150 |
| B2 | 0 |
| C | ~550 per pen (6 pens at most: ~3300) |
| D | ~60 |

The world runs used 1700-3000 steps. Stop repairing a single pen after about 1500 steps spent on it, and move on to
the next pen. Always keep 300 steps for Phase D.

## 5. What the world could not tell (check on the real robot)
- **The side camera:** the world's side render was offset by about 38 px from its own calibration. That made it a good
  test of the refit, but it says nothing about the real camera's error. **Check the Phase A numbers first.**
- **The fingertip feature offsets** (`DEFAULT_POINTS`) come from the world's hand model. The real fin-rays may differ by a
  few px.
- **Grip on a round pen:** in the world, a round (capsule) pen slipped out of the rigid pads, so the world uses square-section
  pens. Real fin-ray pads should wrap the pen, but **watch `opening_m` after the lift** and move gently. The skills already
  use segmented moves while holding a pen.
- **Holder geometry:** the slot depth, the rib height, and how the slots grip a pen ("pushed in") are guesses. In the world
  the seated pen's top was 3.6 mm above the ribs and the push stopped at tool z ≈ 0.026. On the real robot, look at the side
  image after the first push: the new pen must be level with its neighbours. If it is not, push again with a lower
  `push_z` (0.018). The station stops on contact.
- **Pen grasp height:** `z_grasp` 0.012 was assumed. The pads reach about 5 mm below the tool point.
