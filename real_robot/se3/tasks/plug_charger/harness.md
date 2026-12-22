# Harness: plug the white charger into the power strip (two YAM arms)

Read sections 1, 2 and the KEY FACT first. Every script starts with:
```python
import math
from library.skills.motion import safe_move, go_home_checked, radial_angle, eef
from library.skills.perceive import look_at, pixel_xyz, bright_blob
from library.skills.grasp import grasp_top
from library.skills.reorient import rotate_yaw_held, tilt_held
from library.skills.insert import press_down, insert_search, release_and_retreat
from library.skills.align import plan_alignment, blade_line_at, turn_strip
```
Print every return value; look at all three cameras after each phase. `test_plan.py` is the whole plan in one
file (with the world's numbers); copy its phases one at a time, replacing the constants with what you measured.

## 1. Scene and goal

| object | topdown_t0 pixel | looks like | estimated xyz (m) | how sure |
|---|---|---|---|---|
| **white charger** (the object to plug) | (347, 265) | small white cube (~2.7 cm), lying on its side between the two grippers, right of the strip's right end. Its near face (towards the arms) looks darker = probably the prong face, prongs horizontal pointing roughly at -x/+y (~150 deg) | centre (0.31, -0.405, 0.013) | **topdown only**, +-3 cm; prong direction a guess. Re-measure (M1). |
| **power strip** | (290, 238), ends at (250,248) [switch, red] and (333,226) | long white bar 31 x 5 x 2.6 cm, red rocker switch at its LEFT (+y) end, cord leaves to the left; 6 US outlets on the TOP face (2 slots + round ground hole each) | centre (0.40, -0.237); long axis ~97 deg (right end ~3-4 cm farther in +x than the left end); top z 0.025-0.027; outlets at ~4 cm pitch, rightmost outlet ~(0.414, -0.364) | both wrist cams: +-1 cm. Slot direction NOT resolved in t0 frames (see M2). |

Overhead camera sits behind the arms: image bottom = arms; image left = +y = left arm. It reads ~4 cm too far
in +x around the strip. Ignore: door, wall, cables, the strip's cord, the table seam.

**Success contract** (contract.md): prongs fully inside one outlet (charger body flat on the strip's top, upright,
blades invisible), gripper open and away from it, both arms at home. Lying on the strip / still held / half in = fail.

## KEY FACT (tested in the world; the world's robot is the real robot's model)
`tilt=1.57` makes the gripper horizontal with its axis pointing **radially away from the arm's base**, and the
fingers then close **tangentially** (whatever `yaw` you pass, use yaw = radial + pi/2). The only way to point the
prongs DOWN with a top grasp is: grasp the lying charger across the two faces beside the prongs, turn it so the prongs
point AT the arm base, tilt to 1.57. The line joining the two blades then lies **tangential** (blades side by side
when it lay: `sep_mode="across_fingers"`) or **radial** (`"stacked"`) at the socket, set by the socket's position,
not by you. So the **strip is turned** (phase A) until the outlet's slot line matches. `plan_alignment` computes the turn.
Also: change yaw/tilt only high up (z >= 0.12): a reorientation near the table once hit SafetyStop (z < 0.008).
Use the RIGHT arm for everything near the strip's right end (the left arm cannot reach (0.41,-0.36): planned False).

## 2. Plan (right arm; left arm stays home). World cost: ~420 steps of 3600.

### M1 - measure the charger (~25 steps)
```python
r = look_at(robot, [0.31, -0.405, 0.013], arm="right", height=0.20, back=0.10); print(r)
```
LOOK at `wrist_right` (target should be near pixel r["pixel"]). Read by eye: charger centre (u,v) ->
`C = pixel_xyz(robot, "wrist_right", u, v, 0.013)`; prong-tip pixel -> `T = pixel_xyz(..., 0.013)`;
`PHI = atan2(T[1]-C[1], T[0]-C[0])`. Blades: both at the same height = `"across_fingers"`; one above the other =
`"stacked"`. Size: pixel width * r["pixel"][2] / 325. `bright_blob(robot,"wrist_right",u,v,radius=40,z=0.013)` can
refine the centre (it may lock on the strip; trust your eyes).
**Check**: C within 4 cm of the estimate; prongs horizontal. If prongs point straight up/down see section 3.

### M2 - measure the target outlet (~25 steps)
```python
r = look_at(robot, [0.414, -0.364, 0.026], arm="right", height=0.18, back=0.10); print(r)
```
Use the rightmost outlet (nearest the right arm). In `wrist_right` read the two slot pixels and the ground hole;
convert with `pixel_xyz(..., 0.026)`. `S` = midpoint of the two slots; `SLOT_LINE` = angle of slot1->slot2;
`STRIP_AXIS` = angle of the strip's long axis (two points on its near top edge, pointing towards +y end, ~97 deg).
**Check**: slots ~12.7 mm apart, S 2-3 cm in from the near edge, S.x 0.39-0.43.

World lesson: in shifted worlds where the plan used stale numbers, `turn_strip` grabbed the strip off-centre
and swung it 4 cm, and the insert then went past the strip edge. **Always re-measure S after A.**

### A - turn the strip about that outlet (~110 steps, only if |delta| > 0.05)
```python
pa = plan_alignment("right", S, SLOT_LINE, SEP); print(pa)
if abs(pa["delta"]) > 0.05:
    print(turn_strip(robot, "right", S, STRIP_AXIS, pa["delta"]))
```
**Check**: `held_opening` 0.04-0.06 (strip width; < 0.03 = missed it), `turned` ~ delta. Then **repeat M2**
(the outlet may have slid by mm; re-read S and SLOT_LINE) and re-run `plan_alignment`: |delta| < 0.05 to go on.
The cord may drag the strip: if the strip slid instead of turning, re-measure and repeat once.

### G - grasp the charger (~60 steps)
```python
back = 0.006                      # grasp 6 mm behind the centre (keeps the fingers above the strip later)
Cg = [C[0] - back*math.cos(PHI), C[1] - back*math.sin(PHI)]
g = grasp_top(robot, Cg, yaw=PHI + math.pi/2, arm="right", grasp_z=0.013, approach_h=0.09, lift_z=0.12); print(g)
```
**Check**: holding True, opening ~ cube width (0.024-0.030; world: 0.025); cameras: charger between the fingers, off the table.

### R - prongs to the base, then tilt 90 deg above the outlet (~110 steps)
```python
want = radial_angle("right", eef(robot, "right")) + math.pi
d = (want - PHI + math.pi) % (2*math.pi) - math.pi
rr = rotate_yaw_held(robot, "right", d); print(rr)
yaw_t = radial_angle("right", S) + math.pi/2
t = tilt_held(robot, "right", [S[0], S[1], 0.13], yaw=yaw_t, tilt=1.57, n_inc=3); print(t)
```
**Check**: `rr["turned"]` ~ d (+-0.15). `t["opening"]` unchanged. topdown/wrist: gripper horizontal pointing away from
the right base, charger at its tip with the prongs DOWN (prongs visible below the body in topdown, nothing on top).
If the prongs point UP (turned was d+-pi): tilt back (`tilt_held(..., tilt=0.0)`), `rotate_yaw_held(robot,"right",math.pi)`, re-tilt.

### I - insert (~40-250 steps)
Heights (tool point, h = cube size, L = prong length 0.016): `z_full = 0.026 + h/2 + back`, `z_contact = z_full + L`.
```python
print(safe_move(robot, [S[0], S[1], z_contact + 0.02], arm="right", yaw=yaw_t, tilt=1.57))
```
LOOK (topdown + wrist_right): blades over the slots, blade line along the slot line. Then
```python
ins = insert_search(robot, "right", S, z_contact, z_full, yaw=yaw_t, tilt=1.57, step=0.003, rings=2); print(ins)
```
**Check**: `inserted` True and no `too_low` (z_end within -3..+4 mm of z_full; `too_low` = the charger slid off the strip edge: seen in the world when S was 2-4 cm off; world: z_end 0.049, depth 12 mm). topdown: charger body upright on
the strip, its bottom flush with the strip top. Resting on the prong tips = ~1.6 cm higher = not inserted.

### L - let go, go home (~140 steps)
```python
print(release_and_retreat(robot, "right", up=0.06, back=0.06, tilt=1.57))
print(go_home_checked(robot, arm="both"))
```
**Check**: charger still standing in the outlet after the fingers left (topdown); both arms at home
(0.254, 0.003, 0.159) / (0.254, -0.610, 0.155).

## 3. When a check fails
- **Charger not in view (M1)**: `look_at` with height 0.25 or back 0.05; topdown x reads ~4 cm too large.
- **Prongs point up / down at start**: grasp across any face pair, tilt to 1.57 at z 0.12 with the prongs radial,
  lower to tool z ~0.03 over open table, open: it lands rolled 90 deg. Re-do M1 (~150 steps per roll).
- **Wrong sep_mode** (blade line after tilt is 90 deg off the slot line, seen in I's look): lift to 0.13, place the
  charger back on the table, and either roll it (above) or re-run A with the other sep_mode (turn ~90 deg).
- **grasp holding False**: re-measure (M1), re-grasp. **blocked_on_descent**: finger on the cube top: shift 1 cm along yaw.
- **Dropped while turning/tilting**: back to M1 (it is on the table or strip); never sweep it off the table.
- **insert not reached** (z_end ~ z_contact): blades on the strip face. From topdown/wrist estimate the blade->slot
  offset, shift S by it, retry `insert_search(..., step=0.002, rings=2)` (~120 steps). If the blades are angled to the
  slots by > ~5 deg: lift to 0.13, measure SLOT_LINE again and re-turn the strip with A (charger still held: you
  cannot; place the charger on free table at z 0.03 tilt 1.57 first, or re-plan).
- **SafetyStop / planned False**: out of reach or reorienting too low: go up to z 0.13 first; pick an outlet closer
  to the right arm.
- **Charger pulled out on release**: re-grasp is hard (it stands upright): press it down from above with closed
  fingers (tilt 0) at the body top, z = 0.026 + h - 0.005.

## 4. Step budget (3600)
M1+M2 ~50, A ~110 (+M2 again 25), G ~60, R ~110, I ~40-250, L ~140: ~600 nominal. Repairs: at most 2 re-grasps,
3 insertion searches. When steps_used > 2800, stop repairing: release, retreat, `go_home_checked(arm="both")` (needs ~150).

## 5. What the world could not tell
- Charger size, prong direction, blade layout and position (topdown only at t0) -> M1 decides.
- Slot orientation of the real outlets (the t0 frames are too blurry) -> M2 decides SLOT_LINE.
- Real slot fit: my world's holes are lenient (blade play ~3 mm); real slots need ~1-2 mm, and real insertion may
  need force: if blades stop ~3-8 mm in, push again to z_full - 0.008 (a press stops when blocked, only mm of force).
- Whether the strip can be lifted/turned (its weight, the cord's pull) and whether it slides when pressed.
- Whether the charger rotates between the fingers when tilted (check prongs vertical in topdown before inserting).
- World observation: after `insert_search` the gripper opening read -0.003 (it was 0.025 after the tilt) although the
  charger ended up seated: the push may slide the cube up between the fingers. So after I, do not take
  opening as a sign of a drop. Judge by the cameras (cube upright on the outlet) and `z_end`.
- `test_plan.py` uses fixed numbers (the world's values). It succeeded in the nominal world (417 steps) and FAILED in
  the shifted worlds (seeds 1-3) because it does not re-measure. On the real robot the numbers MUST come from M1/M2 and
  from repeating M2 after A.
