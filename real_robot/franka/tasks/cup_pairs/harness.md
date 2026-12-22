# Harness: cup pairs (5 upside-down cups, find a same-coloured pair with the fewest lifts)

Run every script from `/workspace` (`from library.skills.cups import ...`). One phase per script; after each, read the
printed dict AND look at both camera images (`robot.observe()`). Budget 12000 steps; the whole plan costs ~1200-2100.
`test_plan.py` is the dry run of these phases (passed in my world on 5 colourings and perturb seeds 1-3).

## 1. Scene and goal
Five tapered plastic tumblers stand upside down in one row across the table, ~0.47-0.49 m in front of the robot. Cup
positions are FIXED across episodes; cup colours mean nothing. Index order everywhere: 0..4 = robot's right to left =
left to right in the side image.

| i | cup colour | side px t0 (960x540, top disk) | table centre xy (m) | sure |
|---|-----|------------------------|---------------------|------|
| 0 | teal | (186,114) | (0.465, -0.274) | +-1 cm y, +-1.5 cm x |
| 1 | cream/white | (383,116) | (0.472, -0.098) | same |
| 2 | orange-red (white label band) | (546,116) | (0.477, 0.050) | same |
| 3 | amber/yellow | (720,120) | (0.484, 0.208) | same |
| 4 | pale grey | (911,126) | (0.492, 0.385) | same |

Derived from the real side image with the measured calibration (top disk at z=0.10 + near rim edge at z=0, consistent
for height 0.10 +-1 cm and rim radius ~3.9 cm). Cup: height ~0.10 m, rim (on the table) ~7.8 cm, top ~5.7 cm. Grasp:
fingers closing along y (yaw = pi/2), pads 2.5 cm below the top (z 0.075), cup ~6.2 cm wide there (gripper opens 8 cm).
Each cup hides one block (assumed ~2.5 cm cube); colours 2-2-1, new every episode. Yellow tape strips = NOT objects.

**Success**: two same-coloured blocks uncovered at the same time; never two different-coloured blocks left uncovered;
one cup lifted at a time; cups and blocks stay on the table; gripper open, arm at home. Fewer lifts better. See `contract.md`.

## 2. Strategy (optimal: expected 3.67 lifts, max 5; verified by DP over all 2-2-1 colourings with anonymous colours)
`library/skills/strategy.py` `after_lift(colours, open_cup, i)` encodes it. Lift fresh cups in order 0,1,2,3,4; the
cup just lifted is held in the air 13 cm towards the robot:
- no cup open yet -> `park` it (it becomes the open cup);
- same colour as the open block -> `park` -> PAIR -> phase F;
- a colour never seen -> `cover` (back over its own block; the open cup stays open);
- same colour as an earlier, now covered block k -> `park` the held cup, `recover_parked` the open cup (cup o back over
  its block: covering, not a lift), then lift cup k and `park` it -> PAIR -> phase F.
By the 4th fresh lift a match is guaranteed. Never lift a cup whose colour you already know unless it is the partner.
**YOU judge colours** in the side image (zoom around `block.uv`); the skill's `rgb` / `same_colour` are hints. Keep a
written table cup i -> colour name, and `open_cup`.

## Phases

### Phase A: camera check (~450 steps)
```python
from library.skills.calibrate import camera_check
SIDE_POS = [0.82787, -0.00786, 0.64012]
SIDE_ROT = [[0.018428, -0.945408, 0.325369], [0.999826, 0.018407, -0.003143], [-0.003017, 0.32537, 0.945582]]
if robot.observe()["cameras"]["side"]["calib"].get("pos") is None:
    robot.set_camera_pose("side", SIDE_POS, SIDE_ROT)          # the station's measured pose
r = camera_check(robot)   # 8 low points in front of the cups (x>=0.6), finds the fingertip ends, ends at home
print({k: r.get(k) for k in ("n_found","mean_err_px","mean_offset_uv","fit","applied","err_after_px","pos_change_m")})
for p in r["points"]: print(p)
```
Detector: lowest green pixels of each finger (target = tool point - 1.5 cm). It only refits if the fit rms < 6 px.
Check: `n_found` >= 6. On the real robot (calib rms 2.2 px) expect `mean_err_px` <~ 15 and no refit needed. In my
world the fit rms was 13-17 px (a finger whose black pad faces the camera hides its green, so u is off 10-40 px at some
points) and it was NOT applied; my world's renderer also sits ~38 px above `world_to_pixel` (a world artefact).
**The check that matters (no motion, do it now):**
```python
CUPS = [(0.465,-0.274),(0.472,-0.098),(0.477,0.050),(0.484,0.208),(0.492,0.385)]
for x, y in CUPS: print(robot.world_to_pixel("side", [x, y, 0.10])[:2], robot.world_to_pixel("side", [x+0.039, y, 0.0])[:2])
```
First pair must land on each cup's top disk centre (within ~15 px), the second on the cup's lowest rim edge. If all are
off by the same amount, the camera is off: nothing below depends on it strongly (cup xy come from this table and the
wrist; `read_block` searches +-5 cm). Only apply a refit if `fit.rms_px` < 6 and `pos_change_m` < 0.03; if a refit
made things worse, restore with `robot.set_camera_pose("side", SIDE_POS, SIDE_ROT)`. Stop working on calibration
after ~800 steps total.

### Phase B: look at each cup with the wrist camera (~300 steps; advisory)
```python
from library.skills.cups import locate_cup_wrist
for xy in CUPS:
    r = locate_cup_wrist(robot, xy, height=0.10)
    print(r["prior_xy"], r["dxy"], r["accepted"], r.get("area_frac"), r.get("reason"))
```
Use CUPS (fixed positions) unless you see a clear offset. The automatic `dxy` is NOT reliable (in my world off by up
to 1-2.5 cm, it missed a 2.6 cm shift once); do not copy it blindly. Look at each wrist image (tool point 22 cm above
the cup top): the round top should be centred between the two green fingers. `robot.world_to_pixel("wrist", [x, y,
0.10])` is where the prior top centre should be; if the top-disk centre you see is > 25 px away, convert it with
`robot.pixel_to_plane("wrist", u, v, 0.10)` and use that xy (accept only within 3 cm of the prior). Fingers close
along y (self-centring up to ~1.5 cm); an x error > 1 cm is the risky one. Write the final `CUPS` into every later script.

### Phase C: lift a cup (one per script; ~200 steps; COUNTS AS ONE LIFT)
```python
from library.skills.cups import lift_cup
i = 0
r = lift_cup(robot, CUPS[i], height=0.10)
print(r["holding"], r["gripper_opening_m"], r.get("block"), r["grasp_z"])
```
The cup goes straight up to z 0.24 and is held 13 cm towards the robot, so the side camera sees the block.
Check: `holding` True; `gripper_opening_m` ~0.05-0.065 (cup width), not ~0; side image shows the cup in the gripper
(higher in the image than the row) and a coloured block at the cup's old spot; `block.n_px` > 100. Name the colour
yourself (crop around `block.uv`, compare with the already-open block in the SAME image).
- `holding False`, gripper ~closed: missed (position or height). Cup still upright in place? Then fix xy (phase B by eye)
  and retry; if the cup is shorter, `height=0.09`. A failed grasp did not lift the cup, but check the side image.
- Cup slips: lower the grasp, `lift_cup(..., grasp_below_top=0.035)`.
- `block.rgb` looks like the table/cup: block hidden; judge by eye or `robot.move_delta([-0.05,0,0])` then
  `read_block(robot, CUPS[i])` (`from library.skills.cups import read_block`).

### Phase D: act on the held cup (~150-450 steps)
```python
from library.skills.cups import park, cover, recover_parked
gz = 0.075                                # r["grasp_z"] from phase C
park(robot, CUPS[i], gz)                  # "park_first" / "park_done": cup stands at x-0.13, block stays uncovered
cover(robot, CUPS[i], gz)                 # "cover": put it back over its own block
# "switch" (held cup i matches covered cup k; open cup o), all in ONE script, right away:
park(robot, CUPS[i], gz)
recover_parked(robot, [CUPS[o][0]-0.13, CUPS[o][1]], CUPS[o], height=0.10)   # cup o back over its block
r = lift_cup(robot, CUPS[k], height=0.10); print(r["holding"], r.get("block"))  # one more lift
park(robot, CUPS[k], r["grasp_z"])
```
Check (side image): after `cover` the cup stands upright over its spot and no block colour shows at its rim; after
`park` the cup stands upright 13 cm towards the robot and the block is visible. `recover_parked` returns
`holding`; if False, the parked cup is not where expected: look, fix park xy, retry at once (two different blocks
are open meanwhile). Before every `park`, re-check colour equality by eye; if unsure, `cover` instead (costs at most
one extra lift later, never breaks the rule).

### Phase F: finish (~60 steps)
```python
robot.go_home(); s = robot.state(); print(s["gripper_opening_m"], s["eef_pos"], s["steps_used"])
```
Check: side image shows exactly two uncovered blocks of the same colour (+ their two parked cups), the other three
cups over their spots; gripper ~0.08; tool point ~(0.36, 0.0, 0.29). Then stop: no more lifts.

## 3. When a check fails
| symptom | likely cause | repair, cost |
|---|---|---|
| camera_check n_found < 6 | fingers out of view / hidden | ignore, use the static cup check; 0 |
| refit applied, pos_change_m > 0.03 or cup check worse | biased fingertip detections | `set_camera_pose("side", SIDE_POS, SIDE_ROT)`; 0 |
| locate accepted False | low-contrast cup (cream/grey) | use CUPS; 0 |
| holding False | cup missed | fix xy by eye (60), retry (200) |
| colour unclear | glare, partly hidden | move held cup further aside, re-read (40) |
| neighbour cup knocked | travel too low | all travel is at z 0.24; never send long moves below z 0.2 near the cups |
| cup put down crooked, block colour at rim | landed on the block edge | re-grasp it at the same xy and place again: if it was covering, that re-grasp is a LIFT; only do it if the block is clearly visible |

Irreversible: a knocked-over cup, a block dragged away, two different blocks left open. Prevent by: travelling at z
0.24, descending vertically, judging colours by eye before parking.

## 4. Step budget
A 450, B 300, each lift ~200 + decision ~150-450, F 60. Worst case (5 lifts + recover) ~2100 steps in my world (5% of
budget per lift cycle). Stop calibration repairs at ~800 steps total; the game does not need a precise side pose.

## 5. What my world could not tell
- Real cup height (0.10 +-1 cm), taper and stiffness: check `gripper_opening_m` after the first close (~0.06).
- Block size and how the colours look under real light (red vs orange, blue vs purple): compare blocks in one image.
- Whether the real fingertip ends sit 1.5 cm below the tool point (camera_check `pad_dz`); if the camera check shows a
  constant v offset only, that may be this, not the camera.
- Fin-ray grip on a light plastic cup: if it slips, `grasp_below_top=0.035`.
- Park spots (13 cm towards the robot) must be free on the table: look before the first park.
