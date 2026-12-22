# Hang both mugs, let go, return both arms to their recorded start

**Use this as a phase-by-phase camera-guided procedure. Do not run `test_plan.py` unattended on hardware.** That file uses live RGB rim candidates at known model height, but nominal peg and held-handle features. It is not a successful hanging policy: tests exposed grasp drift, rack contact, reach failures and dropped mugs. The checks below are required decisions, not optional commentary.

## Scene and success

The original images are **640×360**; coordinates are `(column,row)` in the original image, not an enlarged display.

| Object | Recognition in initial frames | Nominal world geometry; uncertainty |
|---|---|---|
| Left mug | Overhead rim `(259,305)`, handle `(261,284)` towards image top; pale exterior, brown interior. Not visible in left wrist at t0. | Body xy `(0.19,-0.14)`, rim z≈0.08, diameter≈0.08, height≈0.08. xy ±3 cm; height ±2 cm. |
| Right mug | Overhead rim `(362,255)`, handle `(376,244)`; cream exterior, ochre interior. Right wrist rim near `(65,250)`, loop near `(168,280)`, partially clipped/occluded. | Body xy `(0.34,-0.45)`, rim z≈0.08, diameter≈0.085. xy ±2.5 cm; height ±2 cm. |
| Wooden rack | Tan circular base centered `(309,287)`, post and thin pegs. Candidate upper side tips near `(263,251)` and `(354,255)`; lower side pegs near `(279,271)` and `(337,277)`; projection ending `(312,229)` is ambiguous. | Base xy `(0.268,-0.276)`, radius≈0.09; post top≈0.25; upper side pegs z≈0.23, outward ±y, length≈0.12. Lower side pegs z≈0.12; front/back model pegs z≈0.20. ALL rack dimensions/directions need wrist measurement; ±4 cm. |

Exactly **two visible mugs**, no readable task-related digits or ordering marks. All relevant regions were cropped and enlarged, including wrist frames; the left wrist is empty at start. Ignore room, door, cables and table hardware. `goal.json` records the evidence. Do not infer additional mugs from shadows or rack parts.

**Success:** each mug hangs by its handle on a different rack peg, both grippers have let go, and both arms return to their start. See `contract.md`. Require visible peg-through-handle support and suspended mugs after release/retreat. A cup held near a peg, supported by the base/table, or wedged by its body does not count. Cups may tilt or swing when released; an upright pose is not required.

## Operating conventions

Read `robot_api.md`. World x is away from the arms, y left, z up; table≈0. Use left arm on left side and right on right side. Keep the other arm home unless it is taking a deliberately planned camera view.

```python
from library.skills.mug import (move, survey, measure, capture_rays,
    triangulate_captures, triangulate, open_at_rest, close_at_rest,
    lift, yaw_step, loop_geometry, plan_entry, settle, home)
start = robot.state()  # save before the first move
```

Record live parameters in notes after each measurement. Below, `arm`, `center`, `rim_z`, `theta`, `peg_tip`, etc. mean **those current measured values**. If scripts run in fresh interpreters, paste their current assignments and the needed imports into each script. Do not reuse t0 pixels after a wrist moves.

One motion per decision. All `move` calls use bounded `max_steps` based on distance; they also reject targets outside the documented workspace and straight segments within 10 cm of the other tool. This does not check whole-arm/held-object collisions. Default tilt is **0.26 rad**, not zero: straight-down configurations failed the kinematic probes. Avoid changing tilt while holding; if necessary, remeasure the mug afterwards.

Read returned `motion`, `position_error`, `state`, `steps`. `blocked: True`, >8 mm position error, unexpected yaw change, or object/rack motion: stop and inspect. `planned: False` can accompany an actually reached pose in this controller. On hardware pause and inspect the actual pose/path before any next segment; do not retry the same line automatically. An unblocked `reached: False` short by only a few mm is a warning, not proof of failure. Contact alignment still needs **relative visual accuracy of about 3–5 mm**, regardless of a target being reached.

## 1. Measure before any contact — approximately 250–450 steps

Survey the left mug, tool 20 cm above its initially assumed rim:

```python
print(survey(robot, [0.19,-0.14], 0.08, 'left', clearance=0.20, yaw=1.570796))
obs = robot.observe()
```

**Check:** mug and handle visible, no obstruction, actual tool near z=0.28. Select rim/handle pixels from this current wrist frame. `survey` uses the exact-pose wrist camera for the subsequent measurement; its coarse target uses the uncertain overhead estimate only for safe acquisition.

At this fixed pose, measure the selected rim center at its known height:

```python
m = measure(robot, 'wrist_left', [u,v], rim_z, 'topdown')
print(m)
```

Initially `rim_z≈0.08` is only an assumption. Resolve rim and handle heights before grasping with two exact wrist views. For stationary mugs/rack, the same empty arm can take both views:

```python
first = capture_rays(robot, 'wrist_left', pixels_view_1)
# inspect; choose a clear 4–6 cm lateral shift, retaining 15–25 cm height above the mug
print(move(robot, second_view_xyz, 'left', yaw=1.570796))
obs = robot.observe()
```

Select **the same physical features in the same order**, then:

```python
second = capture_rays(robot, 'wrist_left', pixels_view_2)
print(triangulate_captures(robot, first, second))
```

Require positive ray depths, `ray_sine > 0.15`, mismatch <5 mm, and visually consistent feature identities. A circular opening's apparent ellipse center is not always the projection of its 3D center in an oblique close view: use identifiable rim/handle edges, or several rim points to locate the center. Do not match different far/near rim edges across views.

Use `measure` at the now-known rim height to get final center xy. Optional candidate generation at that fixed height (used in the rehearsal):

```python
from library.skills.vision import fit_round_rim
candidate = fit_round_rim(robot, 'wrist_left', [rough_x,rough_y,rim_z], measured_radius,
                         xy_range=0.035, z_range=0.0, spacing=0.002)
print(candidate)
```

This assumes a pale circular rim and darker interior; inspect the suggested circle/center before passing its pixel to `measure`. Reject boundary fits, poor contrast, occlusion or tilt. It proposes a pixel, not grasp permission, and must not estimate an unknown height. Cross-check its projection in overhead and another wrist view. Overhead disagreement of a few cm is expected; do not overwrite consistent wrist measurements with the overhead estimate. RGB-only fits cannot reliably determine height: an experimental rim fit produced nearly indistinguishable images at heights differing by >1 cm.

If object not in view: shift the empty tool 2–4 cm laterally at safe survey height or change yaw; inspect again. Wrist symmetry can turn the camera to the other side. Do not descend searching for an object.

From these mug-side views, measure the nearby rack too: base position, post top, **peg tips and roots**, peg diameter, direction/slope, free insertion length. The nominal upper peg is visible near the top of the left survey wrist view. Avoid a blanket high move above the rack: z≈0.38 over its center was not established reachable. Use oblique mug-side views and stereo instead. No rack contact is needed for measurement.

Home the empty left arm from the clear mug-side survey pose, then repeat for right:

```python
print(home(robot, 'left'))
print(survey(robot, [0.34,-0.45], 0.08, 'right', clearance=0.20, yaw=0.670796))
obs = robot.observe()
```

Repeat measurement blocks with `wrist_right`; then home right. Record mug diameter, height, handle inner opening dimensions, hole-center offset/direction, inner top edge, two usable pegs. Nominal loop openings in the world are about 26×46 mm; this is not a hardware measurement.

**Peg choice check:** aperture must exceed peg diameter by ≥6 mm in both directions. Choose distinct accessible pegs; nominal candidates are opposite upper side pegs. Confirm enough inboard seating (normally 30–40 mm), clearance to the post and other pegs, and a visible outer tip. A hung mug can rotate until its mass is below the handle: check the **whole possible swing volume**, approximately 10–12 cm below the peg and one cup radius sideways. Lower pegs may obstruct this volume. If either upper side peg fails this check, measure a free front/other peg and plan it explicitly before grasping. Do not carry a mug while still deciding whether any peg fits.

## 2. Pregrasp — 30–60 steps, one mug at a time

Set `center` to measured cup xy, `grasp_z= rim_z-0.02`, `theta=atan2(handle_y-center_y,handle_x-center_x)`, and `grasp_yaw=theta+pi/2`. Body grasp closes perpendicular to the handle radial direction.

```python
print(move(robot, [center[0],center[1],rim_z+0.10], arm, yaw=grasp_yaw))
```

Inspect, then:

```python
print(open_at_rest(robot, arm))
```

**Check:** exterior diameter plus clearance fits the ~9 cm jaw opening; both fingers straddle the body, with no handle/peg/base beneath their descent. If a body grasp cannot fit, an inside/outside rear-rim grasp is possible only after remeasuring the wall and tool offset. A rim-grasp world probe changed the mug's held orientation substantially; treat it as an alternative requiring its own test lift, not a drop-in replacement.

## 3. Descend — 20–40 steps

```python
print(move(robot, [center[0],center[1],grasp_z], arm, yaw=grasp_yaw))
```

**Check:** fingertips are just below the rim on opposite exterior sides; mug stayed upright/still; no handle collision. A blocked or misaligned descent: return to pregrasp, correct measured xy/yaw, then inspect again. Never close on an obviously misaligned rim.

## 4. Close — 12 steps

```python
print(close_at_rest(robot, arm))
```

**Check:** opening is plausible for an exterior body grasp, not nearly zero or caught on a handle/rack. Opening is only a hint: close commands do not prove a grasp. A deliberately chosen rim grasp has a small opening and needs a different visual interpretation.

## 5. Test lift — 10–25 steps

```python
print(lift(robot, arm, 0.03))
obs = robot.observe()
```

**Check:** mug rises with fingers, visible table gap, no slip, no rack motion. Compare two recognizable mug features before/after. If it did not rise, lower gently to its measured table pose, open, retreat and retry after remeasurement (~90 steps). Do not translate sideways with an unconfirmed grasp.

## 6. Carry outside the rack — 50–100 steps

Do not fly over the rack. High targets z≈0.36 and a direct right-mug lift at x≈0.34,z≈0.30 failed reach tests. Use the measured free outer-side corridor. Nominal left mug can lift outside the left tip:

```python
print(move(robot, [center[0],center[1],0.28], 'left', yaw=grasp_yaw))
```

For the nominal right mug, move outward below the upper peg, then toward the base, inspecting between each segment:

```python
print(move(robot, [center[0],-0.48,0.18], 'right', yaw=grasp_yaw))
```

```python
print(move(robot, [0.215,-0.48,0.18], 'right', yaw=grasp_yaw))
```

```python
print(move(robot, [0.215,-0.48,0.28], 'right', yaw=grasp_yaw))
```

These are **tested nominal corridor examples**, not coordinates to reuse after a shifted rack/mug. Recompute from measurements: ensure the whole mug, its handle, fingers and camera clear the peg ends along each segment. A z=0.28 tool does not necessarily put a mug above the rack; it is safe only on an outside route.

**Check after every segment:** held cup follows, orientation/offset still known, rack stationary, actual yaw close to intended. Do not continue an unexpected yaw change near a joint limit. Retrace to last confirmed clear waypoint and choose a lower/outward approach after inspecting.

## 7. Orient and remeasure the held handle — 40–200 steps

Choose yaw so the handle plane normal aligns with the peg axis. For a ±y peg, the handle radial direction should be ±x, with body on the clear side. If already aligned, skip rotation. Otherwise use small steps:

```python
print(yaw_step(robot, arm, target_yaw, max_delta=0.15))
obs = robot.observe()
```

Inspect after each; repeat only as needed. No more than eight small steps without reassessing the plan. Larger necessary rotations require an explicit clear path and fresh geometry. Gripper yaw has pi symmetry but a mug's handle does not: inspect the **actual handle direction**, not just the yaw number.

Measure current `hole_center` (xyz), `inner_top` (xyz on the inside upper loop surface), and `handle_normal`. **Do not reuse the original body-center-to-tool assumption:** tests produced centimetre-scale held offsets and tilt. Repeat this measurement at the final entry pose if the grasp shifts or orientation changes during approach.

For a planar loop, triangulate four identifiable inner-edge points (top, bottom and two opposing sides), then:

```python
h = loop_geometry(robot, top_xyz, bottom_xyz, side1_xyz, side2_xyz)
print(h)
hole_center, inner_top, handle_normal = h['hole_center'], h['inner_top'], h['handle_normal']
```

Check chord lengths against the previously measured aperture and `nonplanarity_m <= 0.005`. A projected empty-hole center is not a marked physical point; matching actual edges across views is safer. Use a clear same-view relation between the peg and handle, backed by wrist geometry. If depth is uncertain, hold the carrying arm stationary and take two views with the **free** wrist, keeping ≥10 cm tool separation and clear arm paths. Moving the carrying wrist while the mug moves with it does NOT provide a stereo baseline for that mug. If the free arm cannot safely see it, use a reachable inspection pose outside the rack, or lower/set the mug back to the table and replan the grasp/view. Do not proceed with an unobservable opening.

## 8. Plan and approach beyond the peg — 40–100 steps

`peg_axis` is a unit vector **from post to outer tip**. `plan_entry` requires an approximately horizontal peg and handle normal aligned within about 20 degrees; a sloped or obstructed peg needs a newly verified plan, not forced insertion.

```python
t = plan_entry(robot, arm, hole_center, inner_top, handle_normal,
               peg_tip, peg_axis, peg_radius, beyond=0.03, insertion=0.035)
print(t)
```

Inspect the computed path. It centers the hole on the peg axis for insertion, then calculates a separate support descent. `t['seat']` is an estimate; observe actual contact. Confirm insertion depth does not collide with post/neighbour and leaves ≥20 mm past the handle plane after seating.

```python
print(move(robot, [t['preinsert'][0],t['preinsert'][1],transport_z], arm, yaw=target_yaw))
```

Inspect, then:

```python
print(move(robot, t['preinsert'], arm, yaw=target_yaw))
obs = robot.observe()
```

**Critical check:** peg tip is still outside the loop plane, centered inside its open aperture; body/fingers clear; rack has not translated or rotated. In world tests, a wrong held offset let the mug body hit the tip during this descent and rotate the rack. A reached pose did not report that failure. If this happens, withdraw while holding, restore a clear pose, and remeasure rack and handle. Do not insert using old coordinates.

At the final preinsert pose remeasure relative alignment. If small corrections are needed, make one 2–4 mm translation, observe, and recompute only the remaining insertion/seat path. Do not blindly call a new preinsert plan if already partly threaded: first establish whether the tip is outside or inside the loop. Avoid a downward move that tries to pass a closed handle loop through a solid peg from above.

## 9. Insert — 15–30 steps

```python
print(move(robot, t['insert'], arm, yaw=target_yaw, tol=0.003))
obs = robot.observe()
```

**Check:** peg visibly passes through the hole, tip ≥20 mm past the loop plane; body/post/other pegs clear and rack stationary. Blocked entry with a stationary rack generally means tip-to-handle/body contact. Reverse along the insertion path while still holding, correct alignment from images, retry once (~45–70 steps). Rack motion means all peg coordinates are stale. Neither `reached=True` nor a 2D overlap proves threading.

## 10. Seat while still holding — 10–25 steps

```python
print(move(robot, t['seat'], arm, yaw=target_yaw, tol=0.003))
obs = robot.observe()
```

**Check:** handle inner upper surface is supported by peg; mug body is free. If necessary use ≤3 mm downward increments, inspecting each, at most 12 mm total correction. A blocked move may be body collision, not support. If the wrong peg or an obstruction caught the mug, reverse while still grasped. Opening is deferred until positive support geometry is visible. If already seated and you need to unthread it, first lift only 3–5 mm within the known aperture to unload the peg (`move` with `tol=0.002`), inspect, then reverse along the peg axis. Do not pull a threaded closed loop vertically over a solid peg.

## 11. Release, settle, retreat — 70–110 steps

Only after confirmed threading/support and swing clearance:

```python
print(open_at_rest(robot, arm))
```

Inspect immediately; then:

```python
print(settle(robot, 20))
obs = robot.observe()
```

**Check:** cup remains supported after fingers separate; expected small settling/tilting is acceptable, sliding towards the tip is not. Check lower pegs/post for interference as it swings. Do not chase a falling mug. A still-centered slipping mug may be regrasped, withdrawn and reseated deeper after remeasurement; otherwise let it settle and inspect its accessible pose.

```python
print(lift(robot, arm, 0.06))
obs = robot.observe()
```

Six centimetres cleared the nominal cup rim; taller hardware needs measured clearance. A 10 cm retreat crossed a reach limit in a probe. If a vertical retreat cannot clear safely, plan another empty-finger exit based on current images. Move to the previously verified outer waypoint, then:

```python
print(home(robot, arm))
```

**Check:** gripper empty, mug remains hanging, arm's path cleared the rack. Do not home through a peg or suspended mug. Reinspect and remeasure the rack after the first load, then repeat phases 2–11 for the other mug on its distinct free peg.

## 12. Final check — ≤160 steps

```python
print(settle(robot, 30))
print(home(robot, 'both', max_steps=120))
obs = robot.observe()
print(robot.state())
```

Both mugs must remain hung by handles on separate pegs, with neither gripper touching, and both arms at saved start. Check maximum joint error <0.08 rad and tool error <0.015 m. Start tool points are approximately left `(0.2542,0.00004,0.15871)`, right `(0.25451,-0.61077,0.15566)`; use saved actual start joints. Grippers should be open/empty. One bounded home retry is reasonable only after a clear path check.

## Budget and repair cutoff

Episode limit 3600 steps. Target ≤2160 in simulation/nominal operation: measurement 250–450, manipulation and live checks 450–650 per mug, final ≤160, about 1310–1910 total. Motion-only rehearsals are shorter because they do not spend control steps acquiring human-selected viewpoints. Read `steps_left` each phase.

Initially allow one regrasp and one insertion retry per mug, ≤300 extra steps per mug. At 1100 remaining, stop discretionary refinement; start another mug only with a confirmed grasp/view/path. Reserve 250 for clearance and home. At ≤300 remaining, do not start a new grasp; if needed place an already-held mug back on a measured clear table spot, withdraw, and home. This is safe recovery, not task success.

For a held-mug table recovery, first withdraw from any threaded peg, then follow the confirmed outside corridor to 8–10 cm above a measured clear table placement. Run each separately and inspect:

```python
print(move(robot, table_preplace_tool_xyz, arm, yaw=robot.state()[arm]['yaw']))
```

```python
print(move(robot, table_release_tool_xyz, arm, yaw=robot.state()[arm]['yaw'], tol=0.003))
```

Only after the mug bottom visibly rests on the table, open, inspect, lift clear and home. Compute release tool height from the **current held bottom-to-tool offset**, not merely the original grasp height if the cup tilted. Budget 100–180 steps; do not release in mid-air to save steps.

An intact accessible dropped mug can be remeasured and retried with ≥700 steps remaining. A broken mug or unusable/fallen rack means stop contact work and return empty arms safely. No special irreversible action count or order is specified; the main irreversible risk is releasing without confirmed support.

## What the world established and what it did not

The robot/controller and camera mounts were exercised; the scene has hollow cup walls, attached open handle loops, a loose wooden rack, six hypothesized pegs, and a table. `compare_*.png` compares all three views. Right wrist mug/handle and overhead object layout are approximate matches, not metrology. Real lighting, texture, table boundary and room are not reproduced.

Test evidence: tilt=0 and high direct lifts failed; outside-side routes with tilt=0.26 reached useful poses. Nominal body grasps lifted cups; held offsets changed; nominal insertion could rotate the rack and release mugs onto the table. Rim-grasp alternatives changed orientation. These are reasons for the explicit test-lift, current-handle, preinsert, rack-motion, threading and release checks above. A successful motion sequence is not a validated hang.

Unresolved on hardware: exact count/directions/heights/slopes of pegs; handle aperture and shape; cup diameter/height/mass and whether exterior grasp fits; grasp drift; real friction and peg retention; rack stability under one mug; clear swing volume; any position measured only overhead. **First action is the high empty-wrist survey and exact-pose measurement, not a grasp.** See `test_results.md` for final recorded rehearsal outcomes.
