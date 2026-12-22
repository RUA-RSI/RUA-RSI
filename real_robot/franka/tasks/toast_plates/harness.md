# Harness: toast_plates (two bread slices out of the toaster, one per plate)

Read this first. Base frame, metres. Skills are in `library/skills/`. **One phase = one script.** Print the returned
dict, then look at the side and wrist images before the next phase. Budget 12000 steps; the nominal plan costs about
2300 (world). There is room for careful retries, not for irreversible mistakes. `test_plan.py` is the same sequence
in one file (it was the dry run in my world).

## 0. Facts learned in the world (same arm / hand / API as the real station)
- **The tool point is at the fingertip end.** A pinch with tool z = z_top - d grips the top d metres of a slice.
- **`holding_something` is not reliable**: closing on nothing gives `gripper_opening_m` ~0.005 and may still say
  True. Use the opening: **< 0.007 = empty**, **0.008-0.019 = one slice** (~1.3 cm thick), **> 0.019 = two slices
  or a tilted slice**.
- **The hand can come out rotated by pi.** yaw 0 and yaw pi are "the same grasp", and the IK picks either depending
  on the joints before the move. Normally at yaw 0 the wrist camera sits on the hand's -y side and looks toward +y
  (tilted ~24 deg down). After some moves (e.g. the camera check) it sits on the +y side looking toward -y. The
  wrist-view skills call `face_wrist(robot, (0, 1))`: it checks the wrist calib and, if needed, turns joint 7 by pi.
  They report `flipped` / `wrist_ok`. **If `wrist_ok` is False, the wrist measurements are garbage.**
- At home the wrist camera looks back at the robot base (as in `frames/wrist_t0.png`). It sees nothing useful there.
- From the side camera the closed fingertips are visible for x >= 0.55. For x < 0.5 the hand hides them.
- A grasp whose pads reach the other slice's top pinches both (opening > 0.019): the skill lets go and retries
  higher.

## 1. Scene and goal
- **Toaster** (FIXED position): light glossy teal toy toaster, chrome dial on its front (+x, facing the side camera),
  chrome lever knob on its +y side (image right). In `side_t0.png` at u 430-590, v 60-215. Front bottom edge at
  v ~210, which is x ~0.52 on the table. Estimate: centre (0.475, 0.018), ~9 x 14.5 cm, body top z ~0.11 (not
  measurable without depth; +-1.5 cm). It must not move or tip: never go below z 0.13 within x 0.42-0.53,
  y -0.06..0.09, except straight down onto a slice top.
- **Two bread slices** standing upright in the toaster, one behind the other along x, faces in the y-z plane. Tan
  crumb face, orange crust band on top. ~8.8 cm wide along y (u 448-555), so **wider than the 8 cm gripper**: grasp
  only across the ~1.3 cm thickness (yaw 0, fingers closing along x). Back slice x ~0.465, front x ~0.495, centre
  y ~0.010. Tops z ~0.15-0.18 (side view alone is ambiguous). The back slice probably sticks up 1-2 cm more (crust
  top v ~72 vs ~107, about the same pixel width although farther away). `locate_slices2` measures this; it is the
  key unknown.
- **Plates**, positions RANDOM each episode (never use the frames/ positions): **orange** (saturated red-orange, hue
  ~15 deg, clearly redder and more saturated than the bread crust) and **dark blue** (dark petrol; the toaster is a
  much lighter teal). ~15 cm across, shallow rim ~1.5 cm, flat floor radius ~6 cm. In side_t0 they were at
  (0.645, -0.143) and (0.656, 0.217); expect them anywhere in front of / beside the toaster.
- **Success**: each plate holds exactly one slice, resting on the plate (not on the rim, not on the table). Either
  slice on either plate. Toaster not moved or knocked over. Gripper open. Arm at home (`finish`). See contract.md.

**Main danger**: the open gripper (8 cm) spans both slices (3 cm apart). Only the slice that sticks up higher can be
pinched alone, with the pads above the other slice's top. Two slices lifted together end up on one plate, and that
cannot be undone: a flat slice is 9 cm wide and cannot be picked up again (it can only be pushed).

## 2. Phases

### Phase 1: camera check (~650 steps)
```python
from library.skills.calibrate import camera_check
r = camera_check(robot)
print({k: r.get(k) for k in ("n_found","mean_err_px","mean_offset_uv","offset_std_px","refit","after_err_px","dropped_points")})
print(r["per_point"])
```
It closes the gripper, takes a reference side image with the arm parked, then visits 8 probe points (yaw 0, closed tips
at z 0.06-0.14 over x 0.56-0.72, y -0.30..0.30). At each it finds the tips by image difference + green/yellow colour,
then compares with `world_to_pixel(tool + (0.01, 0, 0))`: the lowest visible tip pixel is the front finger's bottom
edge, ~1 cm toward +x. If the mean error is > 4 px it refits (leave-one-out removal of up to 2 bad detections). It
applies the fit only if rms < 0.5 x old error and < 6 px. It ends with the gripper open at (0.40, 0, 0.40).
**Check:** `n_found` >= 6. The offsets in `per_point` should be similar (same direction); then a `refit` with
`applied` True and `rms_px` < 5 is good. On the real robot I expect a small error (< 10 px). In my world the
rendering had a constant 37 px v-offset: the check found it (-37.2 px), refit rms 4.4 px, and the plate positions from
the side camera then came out within 2 mm.
- Probe points could hit a plate rim if a plate is right under one: they are at z >= 0.06, so the closed tips clear a
  1.5-2 cm rim. Before running, look at the side image: if a plate lies under a probe point, pass
  `points=[...]` with that point moved 8 cm.
- `n_found` < 5 or scattered offsets: do not refit (it won't). Continue: plates and slices are also measured with the
  wrist camera. Max ~800 steps on this phase.

### Phase 2: plates (~260 steps)
```python
robot.go_home()
from library.skills.locate import locate_plates, refine_plate_wrist
p = locate_plates(robot); print(p)
W = {c: refine_plate_wrist(robot, p[c]["xy"], c) for c in ("orange", "blue")}; print(W)
P = {c: (W[c]["xy"] if W[c].get("xy") and not W[c].get("touches_border") and W[c].get("shift_m", 1) < 0.03 else p[c]["xy"]) for c in W}; print(P)
```
**Check:** both side results are not None, `n_px` > 10000 (world ~19000), `diam_m` 0.13-0.17, `px` on the plate in the
side image. The wrist results: `xy` not None, `touches_border` False, `shift_m` < 0.03 (it was 0.009 in the world).
If the side camera was refit and the wrist disagrees by > 1.5 cm, trust the one whose point projects onto the plate
centre in its own image (`robot.world_to_pixel("side", [x, y, 0.01])` on the side image). The wrist in my world was
biased ~-9 mm in y (render artefact). The side, after the refit, was within 2 mm.
- A plate is None: is the arm hiding it? Run `robot.go_home()` and repeat. A plate within 11 cm of the toaster
  is excluded on purpose (`exclude_r`): pass `exclude_r=0.08`.

### Phase 3: slices (~170 steps)
```python
from library.skills.locate import locate_slices2
s = locate_slices2(robot); print(s)
```
View A (yaw 0, tool at toaster + (0, -0.06, 0.33)): the slices appear as two strips seen from above, which gives each
slice's x. View C (tool at toaster + (0, -0.10, 0.33), looking along the slices toward +y): it scans z down at the
slices' far (+y) end, which gives each slice's top z.
**Check:** `wrist_ok` True, `merged` False, 2 slices, `spacing_x` 0.02-0.045, x within 0.44-0.52, `z_top` 0.12-0.20.
In the world it measured x within 1 mm and z_top within ~4 mm (true tops 0.170 / 0.155, measured 0.174 / 0.160).
**Look at the view-C wrist image** (the arm ends there): both slices are seen end-on. Check by eye which one is higher.
- Δ = z_top(higher) - z_top(lower). **If Δ >= 1.5 cm**: Phase 4 as written. **If 0.8 <= Δ < 1.5 cm**: Phase 4 with
  `start_above=-(Δ-0.004)` (grip only what sticks out above the other slice). **If Δ < 0.8 cm** or unsure: see
  "Equal heights" in section 3.
- `merged` True / 1 slice: one slice leans on the other, or a slice is out of the toaster. Look at the side image and
  at the view-A wrist image before going on.

### Phase 4: pick the higher slice (~150-400 steps)
```python
from library.skills.grasp import pick_slice
hi, lo = sorted(s["slices"], key=lambda r: -r["z_top"])
g = pick_slice(robot, hi["x"], hi["y"], hi["z_top"], other_top_z=lo["z_top"], max_probes=6); print(g)
```
It opens, goes over the slice at z 0.30, then down to tool z = z_top - 12 mm (never lower than other_top + 4 mm), and
closes. Empty: 4 mm lower, again. On the first contact it re-grasps 6 mm deeper. If the opening shows two slices it
lets go before lifting and tries 4 mm higher (twice), then returns `two_slices`. It lifts in 3 cm segments to z ~0.33.
**Check:** `ok`, `opening_m` 0.008-0.019, `opening_after_lift` the same. Side image: one slice above the toaster in the
gripper, **the other still upright in its slot** (if it was dragged up or tilts, note it: Phase 6 re-measures anyway).
- `empty` after all probes: x is off or z_top is wrong. Re-run Phase 3, and look at a wrist image from 20 cm above
  (fingers at the bottom of the image; the crust strip must lie centred between them). Correct x by +-5 mm.
- `two_slices`: nothing was lifted. Look at the side image: is a slice tilted? Re-measure. If Δ is really
  < 0.8 cm, see "Equal heights".
- `dropped_on_lift`: find the slice (side image). If it is back in its slot, re-run Phase 3. If it is on the table,
  see section 3.
Each probe costs ~50 steps.

### Phase 5: lay it on plate A (~300 steps)
```python
from library.skills.place import lay_slice
pr = lay_slice(robot, P["orange"], 0.09 - (hi["z_top"] - g["z_grasp"])); print(pr)
```
The second argument is the hang: tool point to slice bottom (slice height ~9 cm assumed). The skill puts the slice's
bottom edge 5.5 cm from the plate centre, 6 mm above the floor. Then it turns the hand about base y in 6 steps, up
to 55 deg, with the tool point on a circle around that bottom edge, so the slice hinges over its bottom edge across
the plate centre. Then it opens. **Fall direction** (`fall_dir`): -1 = toward the robot (-x), +1 = away. It is chosen
by `choose_fall_dir` so the tilted hand (about 20 cm wide along x) stays out of the keep-out box around the toaster
and the slice still in it (x 0.38-0.56, y -0.10..0.13, z < 0.20). Plates right in front of the toaster get +1.
In the world the slice ended flat, 0.5-3 cm from the centre, in every reachable layout. If the tilt is unreachable
(far plates, e.g. (0.72, 0.30)) it tries the other direction, then falls back to `place_slice` (untilted drop,
less predictable: `fallback` = "place_slice").
**Check:** `tilt_deg` >= 30 and `fallback` None. Side image (go home first, or look past the arm): a tan rectangle
fully inside the orange outline, not over the rim. If it overlaps the rim by > 2 cm, nudge it with the closed
fingertips at z ~0.02 from its outer side, 2-3 cm toward the centre, then lift. This is risky; do it only if clearly
needed.

### Phase 6: pick the second slice (~150-400 steps), Phase 7: plate B (~300 steps)
```python
s2 = locate_slices2(robot, expect=1); print(s2)          # it may have been moved by Phase 4
lo = max(s2["slices"], key=lambda r: r["z_top"]) if s2["slices"] else lo
g2 = pick_slice(robot, lo["x"], lo["y"], lo["z_top"], max_probes=8, min_z=0.125); print(g2)
pr2 = lay_slice(robot, P["blue"], 0.09 - (lo["z_top"] - g2["z_grasp"])); print(pr2)
```
**If `s2["slices"]` is empty or `wrist_ok` is False, do not pick blindly**: look at the view-A/C wrist images and
the side image first. `min_z=0.125` keeps the fingertips above the toaster body (top ~0.11). In my world, an
unbounded probe went down to 0.11 next to a leaning slice and shoved the toaster. Only one slice is left, so the
opening must be 0.008-0.019 (larger: the slice is tilted or leans; look at the image).
The same checks as above. Run the pick and the lay as two scripts if you want to look in between (recommended).
If the remaining slice leans back into the empty slot (one wide strip, low z_top), approach at its actual top x/z
from the wrist images, keep yaw 0, and accept opening up to ~0.03 with no other slice left.

### Phase 8: finish (~80 steps)
```python
from library.skills.place import finish
print(finish(robot))
```
**Check:** `gripper_opening_m` ~0.08, joints ~home [0, -0.628, 0, -2.513, 0, 1.885, 0.785]. Side image: one slice on
each plate, the toaster where it was, the toaster opening empty.

## 3. When a check fails
- **Equal heights (Δ < 0.8 cm)**: a centred pinch catches both. Never lift two together. (a) Re-measure, and look
  at view C yourself. (b) Diagonal corner pinch at the slices' +y end:
  `pick_slice(robot, x_front, y_end - 0.008, z_top, yaw=-0.5)` with y_end = y + 0.044. Check the opening
  (0.008-0.019) before lifting (the skill does), and check by eye that the other slice is untouched. This is
  untested; use it only as the last resort.
- **Wrist camera faces the wrong way** (`wrist_ok` False, `why` "joint 7 limit"): `robot.go_home()`, then repeat the
  phase. From home the first yaw-0 move puts the camera on the -y side.
- **A slice tilted / pushed up in its slot**: re-run `locate_slices2`. Grasp it where its top is now. Keep the
  fingertips above the other slice.
- **Toaster moved**: stop, open, lift straight up. Re-run Phase 3 with `toaster_xy` shifted by what you see. The
  episode probably fails, but still place what you can.
- **Slice on the table, lying flat**: it can't be grasped. You can only push it with the closed fingertips (z ~0.01,
  from its far side) toward a plate; it will not climb the rim well. Avoid this: always check the opening before you
  travel, and travel at z 0.30.
- **Slice on the rim**: push it toward the plate centre with the closed fingertips, 2-3 cm, then lift.
- **Both slices on one plate**: cannot be repaired by grasping. Push the top one off toward the other plate only if it
  is clearly on top; otherwise finish.

## 4. Step budget
Camera check 650, plates 260, slices 170 (x2), pick 150-400 (x2), lay 300 (x2), finish 80: ~2300 nominal (world:
2270-2380). Retries: up to 3 re-measure + re-pick rounds per slice (~1500). **At 9000 steps used**, put whatever you
hold on a free plate, then `finish`. Ending away from home fails everything; `finish` needs ~100 steps.

## 5. What the world could not tell (check on the real robot)
- **Δ (how much higher one slice sticks out), slot spacing, the slices' true height (~9 cm)**: the whole grasp
  depends on Δ. Look at the view-C wrist image. The hang for `lay_slice` assumes 9 cm. If the slice hits the plate
  early (the descent stops short: `eef_pos` z above target) or drops from high, adjust `0.09`.
- **Whether the toaster has a divider between the slots.** My world has one. Without it, the front slice may lean
  back once the back one is out (I saw this before I added the divider).
- Fingertip shape: real fin-ray tips are soft and wedge-shaped. A 1 cm pinch on the crust may let the slice swing
  while the hand tilts in `lay_slice`.
- Slice material / friction, and how a slice rolls when released: the ~2.5 cm the slice falls short of the hinge
  point is world physics. Check every placement in the side image.
- Side-camera pose: my world's render was 37 px off its own calib (a renderer artefact). The real offset should be
  small; trust the camera check's numbers, not mine.
- Plate rim height (~1.5 cm) and flat radius (~6 cm). A 9 x 9 cm slice only just fits flat, so aim at the centre.
