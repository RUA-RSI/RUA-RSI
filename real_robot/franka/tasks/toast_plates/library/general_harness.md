# Harness: toast_plates (two bread slices out of the toaster, one per plate)

Read this first. Base frame, metres. Skills are in `library/skills/`. One phase = one script. Print the returned
dict, then look at the side and wrist images before the next phase. Budget 12000 steps; the nominal plan costs about
2000. There's room for careful retries, not for irreversible mistakes.

## 0. Facts learned in the world (the same robot model as the real station)
- **The tool point is the fingertip end** (contact with a block happens at tool z = block top). A pinch with
  tool z = z_top - d grips the top d metres of a slice.
- **`holding_something` is not reliable**: closing on nothing gives `gripper_opening_m` ≈ 0.005 and still says
  True. Use the opening: **< 0.007 = empty**, **0.008-0.019 = one slice** (~1.3 cm thick), **> 0.019 = two slices or
  a tilted slice**.
- The wrist camera (pose from the encoders) is the precise sensor. At **yaw 0 it sits on the hand's −y side and
  looks toward +y**, tilted 24° down; at yaw ≈ ±π/2 it sits on the +x side and looks toward −x.
- From the side camera the fingers are mostly hidden by the hand (it looks down steeply). It cannot see the tool
  for x < ~0.5 at these heights. So the automatic side-camera check is weak; positions that matter come from the wrist.
- A grasp that only grazes a slice's top edge (< 5 mm of overlap) can flick the slice out of the toaster. A grasp
  whose pads reach the other slice's top tilts that slice. Lifting one slice can drag its neighbour partly up.

## 1. Scene and goal
- **Toaster** (fixed position): light teal toy toaster, chrome dial on its front, chrome lever on its +y side. In
  `side_t0.png` at u 430-580, v 60-210. Estimate: centre (0.48, 0.012), ~8 x 14 cm, body top z ≈ 0.09-0.115
  (uncertain). It must not move or tip.
- **Two bread slices**, upright in two slots that run along y: tan crumb face with an orange crust band on top. Each
  is ~9 cm wide along y (**wider than the 8 cm gripper**, so you can only grasp across the 1.3 cm thickness: yaw 0,
  fingers closing along x) and ~9 cm tall. They are ~3 cm apart in x: back slice x ≈ 0.465, front x ≈ 0.495, centre
  y ≈ 0.012. Tops z ≈ 0.15-0.18. In side_t0 the back slice may stick up 1-2 cm more (this is the key unknown).
- **Plates** (positions RANDOM each episode, never use the frames/ positions): orange (saturated red-orange; much
  redder than the crust) and dark blue (dark petrol; the toaster is a much lighter teal). ~15 cm across, shallow rim.
- **Success**: each plate holds exactly one slice, resting on the plate (not on the rim, not on the table). Either
  slice on either plate. Toaster not moved. Gripper open. Arm at home (`robot.go_home()` / `finish`).

**Main danger**: the open gripper (8 cm) spans both slices (3 cm apart). Only the slice that sticks up higher can be
pinched alone, above the other slice's top. Two slices lifted together end up on one plate, which can't be undone:
a slice lying flat is 9 cm wide and cannot be grasped again.

## 2. Phases

### Phase 1: camera check (~450 steps)
```python
from library.skills.calibrate import camera_check
r = camera_check(robot); print({k: r.get(k) for k in ("n_found","mean_err_px","mean_offset_uv","offset_std_px","consistent","refit")}); print(r["per_point"])
```
Check: in the side images taken at each point, are the green pads where `per_point` predicts (pred vs found)?
It refits only if the offsets are consistent (`consistent` True, spread < 0.6 x mean). If `found` is scattered
(spread > 15 px), ignore it: the plan below does not need a precise side pose (plates and slices are measured with
the wrist camera). Do not spend more than ~600 steps here.

### Phase 2: plates (~250 steps)
```python
robot.go_home()
from library.skills.locate import locate_plates, refine_plate_wrist
p = locate_plates(robot); print(p)
P = {c: refine_plate_wrist(robot, p[c]["xy"], c) for c in ("orange", "blue")}; print(P)
```
Check: both side results are not None, `n_px` > 2000, `diam_m` 0.12-0.18. The wrist results have `xy` not None,
`touches_border` False, and `shift_m` < 0.05; the wrist image should show the whole plate near the centre. Use
`P[c]["xy"]` (wrist; ~1 cm). If a wrist result is None or touches the border, use the side `xy`.

### Phase 3: slices (~150 steps)
```python
from library.skills.locate import locate_slices2
s = locate_slices2(robot); print(s)
```
It takes view A from above (gives each slice's x) and view C from the −y side looking along the slices (gives each
slice's top z at its far +y end).
Check: 2 slices, `spacing_x` 0.02-0.045, x ≈ 0.45-0.51, `z_top` 0.12-0.20. **Look at the view-C wrist image** (the
arm ends there). Both slices are seen end-on, side by side; check by eye that the order (which is higher) agrees.
In my world it measured x within 1 mm and z_top within 2-4 mm (Δ 1.6 cm vs true 1.5; 3.0 vs 3.0), but its wrist
render is ~7 px off, so real accuracy may differ. If it finds < 2 slices: a slice may be out of the toaster (look
at the side image), or the strips merged in view A (use the side image's top rows instead).
- Δ = z_top(higher) − z_top(lower). **If Δ ≥ 1.5 cm**: Phase 4 as written. **If 0.8 cm ≤ Δ < 1.5 cm**: Phase 4 with
  `start_above=-(Δ-0.004)`, i.e. grip only what sticks out above the other slice. **If Δ < 0.8 cm** or unsure: see
  "Equal heights" in section 3.

### Phase 4: pick the higher slice (~150-400 steps)
```python
from library.skills.grasp import pick_slice
hi, lo = sorted(s["slices"], key=lambda r: -r["z_top"])
g = pick_slice(robot, hi["x"], hi["y"], hi["z_top"], other_top_z=lo["z_top"], max_probes=6); print(g)
```
It starts at tool z = z_top − 12 mm (never lower than other_top + 4 mm) and closes. If empty it goes 4 mm lower
and tries again. On first contact it re-grasps 6 mm deeper. If the opening shows two slices it lets go before
lifting and tries 4 mm higher (twice), then returns `two_slices`.
Check: `ok`, `opening_m` 0.008-0.019, side image: one slice lifted, **the other still upright and seated in its
slot** (it may have been dragged up; if it stands visibly higher or tilted, write it down: re-run Phase 3 before
Phase 6).
- `empty` after all probes: the x is off or z_top is too high. Re-run Phase 3. Use the wrist image at 20 cm above
  (fingers at the bottom of the image, the crust strip must be centred between them) to correct x by ±5 mm.
- `two_slices`: stop. Look at the side image: is a slice tilted? Do not lift anything. Re-measure. If Δ is
  really < 0.8 cm, see "Equal heights".
- `dropped_on_lift`: find where the slice went (side image). If it is back in its slot, re-run Phase 3. If it is on
  the table, see section 3.
Every probe costs ~50 steps.

### Phase 5: lay it on plate A (~250 steps)
```python
from library.skills.place import place_slice
pr = place_slice(robot, P["orange"]["xy"], 0.09 - (hi["z_top"] - g["z_grasp"])); print(pr)
```
The second argument is the hang (tool point to slice bottom; slice height ~9 cm assumed). The hand is tilted 25°
so the slice's bottom leads, the bottom is put ~1 cm above the plate floor, about 4 cm on the +x side of the centre,
and the gripper opens. The slice falls toward −x and lies about centred (world: 1.5-2.5 cm from the centre, on the
plate; once it fell the other way, ending 4.6 cm off). For plates far to the side (|y| ≳ 0.25) the tilted pose can be
unreachable: it then tries the other tilt and finally drops untilted at the centre (`tilt_rejected` True). An untilted
slice lands ~4.5 cm off-centre along x, possibly on the rim: check it, and nudge it if needed. Check: side image shows a tan rectangle inside the orange outline. If `tilt_rejected`, it was dropped
untilted at the centre. If it sticks out over the rim by > 2 cm, nudge it with the closed fingertips at z ≈ 0.02
from its outer side, 2-3 cm toward the centre, then lift (risky; only if clearly needed).

### Phase 6: pick the second slice (~150-500 steps), Phase 7: plate B (~250 steps)
```python
s2 = locate_slices2(robot); print(s2)          # it may have been moved by Phase 4
lo = max(s2["slices"], key=lambda r: r["z_top"]) if s2["slices"] else lo
g2 = pick_slice(robot, lo["x"], lo["y"], lo["z_top"], max_probes=10); print(g2)
pr2 = place_slice(robot, P["blue"]["xy"], 0.09 - (lo["z_top"] - g2["z_grasp"])); print(pr2)
```
Only one slice is left, so the opening must be 0.008-0.019. The same checks apply. If the remaining slice is
tilted/leaning, approach at its actual top (from the view-C image) and keep yaw 0.

### Phase 8: finish (~80 steps)
```python
from library.skills.place import finish
print(finish(robot))
```
Check: `gripper_opening_m` ≈ 0.08, joints ≈ home [0, −0.628, 0, −2.513, 0, 1.885, 0.785]. Side image: one slice on
each plate, toaster unmoved.

## 3. When a check fails
- **Equal heights (Δ < 0.8 cm)**: a centred pinch catches both. Do not lift two together. Options: (a) re-measure
  from a closer view C (`locate_slices2` and look). (b) Pinch the FRONT slice while keeping the rear finger above
  the back slice: you can't, they are the same height. (c) Diagonal corner pinch at the slices' +y end:
  `pick_slice(robot, x_front, y_end - 0.008, z_top, yaw=-0.5)` with y_end = y + 0.045. Check the opening (0.008-
  0.019) before lifting, and check by eye that the other slice is untouched. This is untested; use it only as the
  last resort.
- **A slice tilted / pushed up in its slot**: re-run `locate_slices2`. Grasp it where its top is now. Keep the
  fingertips above the other slice.
- **Toaster moved**: stop pushing, open, lift. Re-locate with `toaster_xy` shifted by what you see. The episode
  probably fails, but still place what you can.
- **Slice on the table, lying flat**: it can't be grasped. You can only push it with the closed fingertips (z ≈ 0.01,
  from its far side) toward a plate. It will not climb the rim well. Avoid this: always check the opening before
  you travel, and travel at z 0.30.
- **Slice on the rim**: push it toward the plate centre with the closed fingertips, 2-3 cm.

## World results (test_plan.py = these phases)
scene.xml (Δ 1.5 cm): success, 1702 steps. Perturb seeds 1, 2: success, ~1700 steps. Seed 3: the perturbation pushed
one slice out of the toaster before the start, so it stopped with "fewer than 2 slices". scene_d30 (Δ 3 cm): both
slices placed, but one fell toward +x and ended 4.6 cm off-centre (fail by my 4.5 cm rule). scene_alt (plates at y
+0.30 / −0.25): the tilt was unreachable for the far +y plate, the slice was dropped untilted, and it ended too far
off-centre. So the lay-down is the weakest step after the grasp: check every placement in the side image.

## 4. Step budget
Camera check 450, plates 250, slices 150 (x2), pick 150-400 (x2), place 250 (x2), finish 80: ~2000-2500. Retries:
up to 3 re-measure + re-pick rounds per slice (~1500). At 9000 steps used, place whatever you hold on a free plate,
then `finish`. Ending away from home fails everything.

## 5. What the world could not tell (check on the real robot)
- **Δ (how much higher one slice sticks out), slot spacing, the slices' true height (~9 cm)**: the whole grasp
  depends on Δ. Look at view C.
- Fingertip shape: in the world the pads reach the tool point. Real fin-ray tips are wedge-shaped, thicker above,
  and may rub the neighbouring slice while lifting.
- Slice material: foam/plastic, friction, whether 1 cm of pad overlap holds it.
- Side-camera pose (the world renders it ~38 px off its reported calib, so the camera check there was not
  meaningful).
- `locate_slices` and `locate_slices_wrist` in locate.py are older variants. They are not used; use `locate_slices2`.
- Plate rim height (~1.5 cm) and flat radius (~6 cm). A 9 x 9 cm slice only just fits flat, so aim at the centre.
