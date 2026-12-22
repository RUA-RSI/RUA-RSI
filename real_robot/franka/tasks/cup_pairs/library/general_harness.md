# Harness: cup pairs (5 upside-down cups, find a same-coloured pair with the fewest lifts)

Run every script from `/workspace` (skills import as `from library.skills.cups import ...`). One phase per script; look at
the printed dict and BOTH camera images after each. Budget 12000 steps; the whole plan costs ~1400-2100 steps.

## 1. Scene and goal
Five tapered plastic tumblers stand upside down in one row across the table, ~0.47-0.49 m in front of the robot. The cup
positions are fixed across episodes (cup colours mean nothing). Order used everywhere (index 0..4, robot's right to left,
= left to right in the side image):

| i | cup | side px (960x540, t0) | table centre xy (m) | sure |
|---|-----|------------------------|---------------------|------|
| 0 | teal   | (210,155) | (0.463, -0.270) | +-1.5 cm (x less sure than y) |
| 1 | white/cream | (390,155) | (0.471, -0.100) | +-1.5 cm |
| 2 | orange | (540,158) | (0.478, 0.048) | +-1.5 cm |
| 3 | amber/yellow | (700,162) | (0.483, 0.207) | +-1.5 cm |
| 4 | pale grey | (880,165) | (0.490, 0.388) | +-1.5 cm |

Cup size from the side image: height ~0.10 m (+-1.5 cm), rim (on table) diameter ~7.7 cm, top (closed base) ~5.7 cm.
Grasp: fingers closing along y (yaw = pi/2), pads 2.5 cm below the top (z ~0.075), where the cup is ~6.2 cm wide.
Each cup hides one block (size unknown, assume ~2.5-3 cm); colours are 2-2-1 and new every episode.
Yellow tape strips on the table are NOT objects.

**Success** (task's terms): two blocks of the same colour uncovered at the same time; never two different-coloured
blocks left uncovered; one cup lifted at a time; cups and blocks stay on the table; gripper open, arm at home.
Fewer lifts is better. See `contract.md`.

## 2. Strategy (optimal, expected 3.67 lifts, max 5)
`library/skills/strategy.py` (`after_lift`) encodes it. Keep the FIRST lifted cup parked (block open). Lift fresh cups in
order 0,1,2,3,4. For the cup just lifted (held in the air, aside):
- no cup open yet -> `park` it (open cup = this one);
- same colour as the open block -> `park` it -> PAIR -> phase F (finish);
- a colour never seen -> `cover` (put it back over its block; open cup stays open);
- same colour as an earlier, now covered block k -> `park` it, then `recover_parked` the open cup (put the first cup back
  over its block: covering, not a lift), then lift cup k and `park` it -> PAIR -> finish.
By the 4th fresh cup a match is guaranteed (3 distinct colours seen). Never lift a cup whose colour is already known
unless it is the partner (the "switch" case). **YOU judge colours from the side image** (the skill's `rgb` and
`same_colour` are hints). Keep a written table: cup i -> colour name.

## Phases

### Phase A: camera check (~350 steps)
```python
from library.skills.calibrate import camera_check
r = camera_check(robot)          # 8 points in front of the cup row, ends at home
print({k: r.get(k) for k in ("n_found","mean_err_px","mean_offset_uv","fit","applied","err_after_px")})
```
Check: `n_found` >= 6. The detector uses the centroid of the GREEN fin-ray fingers, which sits ~3-5 cm above the tool
point, so `mean_offset_uv` of about (0, -20..-45) px (detected above predicted) is EXPECTED and is not a camera error;
the skill only applies a refit if the fit rms < 5 px. In my world the fit rms was ~17 px (one finger hides the other),
so it was not applied: that is fine. **Do NOT apply a refit by hand with pad_dz=0** (it tilts the camera by degrees).
Static check that matters (no motion): `robot.world_to_pixel("side", [x, y, 0.10])` for each cup centre must land on the
cup's top disk in the side image (within ~15 px), and `[x+0.0385, y, 0]` on the cup's lowest rim edge. If they are off
by a consistent amount, nothing below breaks: cup positions come from the wrist camera, and `read_block` searches a
+-5 cm window. Only if the offset is > 40 px, enlarge `read_block(..., win_m=0.08)` and rely on your eyes.

### Phase B: look at each cup with the wrist camera (~5 x 60 = 300 steps; advisory)
```python
from library.skills.cups import locate_cup_wrist
PRIOR = [(0.463,-0.270),(0.471,-0.100),(0.478,0.048),(0.483,0.207),(0.490,0.388)]
for xy in PRIOR:
    r = locate_cup_wrist(robot, xy, height=0.10)
    print(r["prior_xy"], r["dxy"], r["accepted"], r.get("area_frac"), r.get("reason"))
CUPS = PRIOR
```
The cups do not move between episodes, so **use PRIOR** unless you see a clear offset. The automatic `dxy` is NOT
reliable (in my world it was off by up to 2 cm: shadows and the cup's sides bias it), so do not copy it blindly.
What to check by eye in each wrist image (taken with the tool point 22 cm above the cup top): the cup's round top
should lie centred between the two green fingers. `robot.world_to_pixel("wrist", [x, y, 0.10])` gives where the prior
top centre should be; if the visible top-disk centre is > 25 px away from it, convert the disk centre you see with
`robot.pixel_to_plane("wrist", u, v, 0.10)` and use that xy for this cup (accept only if within 3 cm of the prior).
Also confirm with the side image: `robot.world_to_pixel("side", [x, y, 0.10])` on the cup's top disk.
Grasp tolerance: the fingers close along y (self-centring for y errors up to ~1.5 cm); an x error > 1 cm is the risky
one. Write the final `CUPS` list in your notes; every later script repeats it literally.

### Phase C: lift a cup (one per script; ~150 steps; COUNTS AS ONE LIFT)
```python
from library.skills.cups import lift_cup
CUPS = [...]            # from phase B
i = 0
r = lift_cup(robot, CUPS[i], height=0.10)
print(r["holding"], r.get("block"), r["grasp_z"])
```
The cup is lifted straight up to z 0.24 and held 13 cm towards the robot, so the side camera sees the block.
Check: `holding` True; `gripper_opening_m` ~0.06 (cup width) not ~0; the side image shows the cup in the gripper and
the coloured block at the cup's old spot; `block.rgb` not None and `n_px` > 100. Name the block's colour yourself (zoom
the side image around `block.uv`).
- `holding False`, gripper ~closed: missed the cup (position/height). The cup was not lifted (check the side image: cup
  still there, upright). Re-run phase B for this cup, retry; if the cup is shorter than 0.10, use `height=0.09`.
- Cup slipped / fell while lifting: stop, look; if it is tipped over on the table, grasp it from the side is not
  supported: pick it upright-standing only. Avoid by checking `gripper_opening_m` > 0.04 right after the close.
- `block.rgb` looks like the table or the cup: block hidden by the held cup/arm; judge from the image, or move the held
  cup further: `robot.move_delta([-0.05, 0, 0])` and `read_block(robot, CUPS[i])`.

### Phase D: decide and act on the held cup (~100-250 steps)
Use the rule in section 2 (or `after_lift(colours, open_cup, i)`). Then one of:
```python
from library.skills.cups import park, cover, recover_parked
park(robot, CUPS[i], grasp_z)            # leave it standing 13 cm towards the robot; block stays uncovered
cover(robot, CUPS[i], grasp_z)           # put it back over its own block
# "switch" case (held cup i matches covered cup k; open cup o):
park(robot, CUPS[i], grasp_z)
recover_parked(robot, [CUPS[o][0]-0.13, CUPS[o][1]], CUPS[o], height=0.10)   # cup o back over its block
# then phase C for k, then park(robot, CUPS[k], grasp_z)
```
`grasp_z` is `r["grasp_z"]` from phase C (0.075 for height 0.10).
Check: side image: after `cover` the cup stands upright over its block and no block colour is visible there; after
`park` the cup stands upright at x-0.13 and the block is uncovered. If a covered cup sits crooked (block visible at the
edge): re-grasp and re-place it (`lift_cup` on the same spot is a lift! Prefer nudging only if the block is still
mostly covered; covering again is free only when the cup is already off the block).
Before parking, look: the park spot (13 cm towards the robot) must be free.

### Phase F: finish (~60 steps)
```python
robot.go_home(); print(robot.state()["gripper_opening_m"], robot.state()["eef_pos"])
```
Check: side image shows exactly two uncovered blocks of the same colour (plus their two parked cups), all other cups
over their blocks; gripper 0.08 open; tool point ~(0.36, 0, 0.33).

## 3. When a check fails
| symptom | cause (seen in my world) | repair, cost |
|---|---|---|
| camera_check n_found < 6 | fingers hidden / out of view | ignore, use the static cup check; 0 steps |
| camera_check fit applied with large pose change (> 3 cm or > 2 deg) | green-centroid bias | re-set the measured pose: `robot.set_camera_pose("side", calib_pos, calib_rot)` from `frames/side_t0_calib.json` numbers: pos [0.82787,-0.00786,0.64012] |
| locate accepted False | low contrast cup | use prior xy; 0 steps |
| holding False | cup missed | re-locate (60), retry lift (150) |
| block colour unclear | glare, block partly visible | move held cup further aside, re-read (40) |
| knocked a neighbour cup | travel too low | all travel is at z 0.24; never send long moves below z 0.2 near cups |

Irreversible: a cup knocked over or a wrong colour judgement (two different blocks left open -> rule broken). Before
every `park`, re-check the colour equality in the side image yourself; if unsure, `cover` instead (costs at most one
extra lift later, but never breaks the rule).

## 4. Step budget
A 350, B 300, each lift+decision ~300, finish 60: worst case (5 lifts + recover) ~2200 steps. Stop repairing calibration
after 600 steps total in A; the game itself does not need a precise side pose.

## 5. What my world could not tell
- Real cup height (0.10 assumed, +-1.5 cm) and taper: check `gripper_opening_m` after the first close (~0.06 expected).
- Block size/colour appearance under real light: blocks may be similar colours (e.g. red vs orange); compare side by
  side in the same image when both are open.
- My world's side render was ~35 px above `world_to_pixel` (likely a world artefact); the real calibration rms was
  2.2 px. Use the static cup check in phase A.
- Whether picking a parked cup back up (recover_parked) is counted as a lift by the scorer: the rules say covering does
  not count; this happens only in the "switch" case.
- Grip of a light plastic cup by fin-ray pads: if it slips, lower the grasp (`grasp_below_top=0.035`).
