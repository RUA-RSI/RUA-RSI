# Harness: fruit_basket (Franka FR3, side + wrist camera, no depth)

Read this first. Run each phase as a short script (`from library.skills... import ...`), print the returned dict, then
LOOK at both camera images before the next phase. All positions: robot base frame, metres, table top z = 0.
Side image (960x540): the robot comes in from the TOP; image right = base +y (robot's left), image down = base +x (away
from the robot). Left basket in the image = base -y.

## 1. Scene and goal
| object | role | how to recognise (side image) | t0 pixel (side_t0.png) | est. xyz (t0 layout) | size (m) |
|---|---|---|---|---|---|
| colander (left basket) | DESTINATION, fixed | blue, perforated grid, conical, left half | centre ~(280,225) | rim centre (0.578, -0.18), rim z ~0.10, rim radius ~0.15 | |
| solid bowl (right basket) | SOURCE, fixed | blue, solid, right half | centre ~(735,225) | rim centre (0.585, 0.21), rim z ~0.10, rim radius ~0.16 | |
| banana | FRUIT -> colander | saturated lemon yellow, smooth, curved crescent, ~18 cm | (665,225) | (0.565, 0.19) | 0.18 x 0.035 |
| orange (tangerine) | FRUIT -> colander | deep uniform orange ball, dark stem dot | (745,213) | (0.554, 0.241) | Ø 0.065 |
| mango | FRUIT -> colander | oval, red -> orange -> yellow gradient | (760,295) | (0.636, 0.243) | 0.12 x 0.065 |
| corn | vegetable, stays | PALE cream yellow, kernel texture, straight, thicker than banana | (645,180) | | 0.16 x 0.045 |
| eggplant | vegetable, stays | very dark purple, glossy | (795,210) | | 0.155 x 0.05 |
| napa cabbage | vegetable, stays | pale translucent mint green, ribbed leaves | (675,275) | | 0.125 x 0.065 |

**The layout inside the right basket is random every episode: never use the t0 pixels/xyz of the toys. Find them again
in the live side image.** Basket positions are fixed (±1 cm from the image estimate; check in the live image).
Banana vs corn: both yellow. Banana = deeper, smoother yellow, curved, pointed dark tips; corn = paler, bumpy, straight,
blunt. Orange vs mango: orange = round, one uniform orange; mango = elongated, red at one end, yellow at the other.

Heights (no depth, estimated): right-basket floor ~z 0.01-0.02; toys lying on the floor have their visible centre at
z_mid ≈ 0.03 (banana), 0.04 (orange, mango, corn, eggplant, cabbage). A toy lying ON another toy: add ~0.04.
Confidence: basket xy ±1 cm, rim height ±2 cm, toy heights ±1.5 cm.

**Success contract** (see contract.md): banana, orange, mango all inside the colander; corn, eggplant, cabbage all inside
the right bowl (none on the table, none in the colander); neither basket moved or tipped; gripper open; arm at home
(`robot.go_home()` as the last command).

## 2. Phases

### Phase 0: camera check (~450 steps)
```python
import math, json
from library.skills.calibrate import calibrate_side
MEAS_POS = [0.82787, -0.00786, 0.64012]
MEAS_ROT = [[0.018428,-0.945408,0.325369],[0.999826,0.018407,-0.003143],[-0.003017,0.32537,0.945582]]
r = calibrate_side(robot, MEAS_POS, MEAS_ROT)
print(json.dumps({k: r[k] for k in r if k not in ("uv", "xyz", "rot")}))
```
Check: `n_seen` >= 6; if `refit` is True, `fit_rms_px` < 3 and `err_after_px` all < 5. If `median_before_px` <= 4 no
refit is needed (fine). Robot back home.
If it fails:
- `n_seen` < 6: the pads were not detected (occluded by the arm, lighting). Look at the side image; pass `points=` with
  other positions (all z >= 0.22, x 0.40-0.70, y -0.32..0.25, spread over the image) and retry once (~450 steps).
- fit_rms_px > 4 or a single point with a huge error: one detection is wrong (e.g. picked up the cabbage). Re-run once.
  If still bad, keep the measured pose (`robot.set_camera_pose("side", MEAS_POS, MEAS_ROT)`) and rely on the wrist
  refinement (the wrist camera is accurate to 2-4 mm).

### Phase 1: measurement (0 steps)
Look at the live side image (`robot.observe()["cameras"]["side"]["rgb"]`, save/inspect it). For each of the six toys
write down a pixel ON the toy (pick a pixel well inside it, on the colour that identifies it: the red/orange part of
the mango is fine, avoid the yellow end that touches the banana/corn), and note which toys lie on top of others.
```python
from library.skills.locate import locate_object
seeds = {"banana": (u, v), "orange": (u, v), "mango": (u, v), "corn": (u, v), "eggplant": (u, v), "cabbage": (u, v)}
zmid = {"banana": 0.03, "orange": 0.04, "mango": 0.04, "corn": 0.04, "eggplant": 0.04, "cabbage": 0.04}
for k, (u, v) in seeds.items():
    r = locate_object(robot, u, v, zmid[k])
    print(k, {x: r.get(x) for x in ("xyz", "grasp_yaw", "length_m", "width_m", "n_px", "bbox", "error")})
```
Check: every toy found; length/width close to the sizes in the table (±40%). length much too big -> the colour leaked into
a neighbour (banana<->corn, orange<->mango): re-run that one with `tol=25`, or a seed nearer the toy's middle. All xy
inside the right bowl (within 0.13 m of (0.585, 0.21)).

### Phase 2-4: one fruit per phase (~350-450 steps each)
Order: the fruit least covered by others first. If a VEGETABLE lies on top of a fruit, first run Phase V (below).
```python
from library.skills.task import transfer_object
COLANDER = (0.578, -0.18, 0.0)
r = transfer_object(robot, seed_uv=(u, v), z_mid=0.04, grasp_z=0.035, dest_xyz=COLANDER, release_z=0.17)
print({k: r[k] for k in ("used_xyz", "used_yaw", "ok")}, r["side"].get("length_m"), r["wrist"], r["pick"], r["place"])
```
Grasp heights (tool point = between the pads): banana `z_mid 0.03, grasp_z 0.025`; orange `z_mid 0.04, grasp_z 0.035`;
mango `z_mid 0.04, grasp_z 0.035`. If the fruit lies on another toy: +0.04 on both.
Re-take the seed pixel from the CURRENT side image before every phase (toys shift when a neighbour is removed).
Check: `ok` True, `pick.holding` True with `pick.opening_m` 0.02-0.075; the side image shows the fruit in the colander
and nothing new on the table; right bowl not moved (rim in the same place as before).
If it fails:
- `pick.holding` False (gripper closed fully): missed. Look at the side image: did the fruit move? Re-seed and re-run
  the phase. Second miss: try `use_wrist=False`, or `yaw=` rotated by pi/2 (orange: any yaw), or grasp_z -0.01.
- `pick.descend_error_m` > 0.01: the fingers hit something before reaching grasp_z (another toy or the bowl floor).
  Do not go lower. Re-run with grasp_z +0.015.
- `ok` False after holding: dropped on the way. Find it in the side image: if it fell into the colander, fine; if it is
  on the table, pick it from the table (`z_mid`=half its thickness, `grasp_z` = 0.6 * thickness).
- `wrist.error` or a large `wrist.shift_m` (ignored above 4 cm): the side estimate is used; check the wrist image.
- A vegetable came along (it was stuck to the fruit) or fell in the colander: pick it out (transfer_object with
  dest = right bowl centre (0.585, 0.21), release_z 0.17) immediately.

### Phase V (only if needed): move a vegetable out of the way (~400 steps)
Put it elsewhere INSIDE the right bowl if there is room (dest = a free spot in the bowl, release_z 0.17), otherwise on
the table at TABLE_SPOT = (0.33, 0.45, 0) (left of the robot, clear of both baskets), release_z = 0.08. A vegetable on the
table MUST be put back into the right bowl before the end (dest (0.585, 0.21), release_z 0.17; seed it on the table with
z_mid = half its thickness, grasp_z = 0.6 * thickness).

### Phase 5: final check and home (~60 steps)
```python
from library.skills.manip import park
print(park(robot))
```
Check: gripper 0 (open), eef ≈ (0.36, 0, 0.33); side image: three fruits in the colander, three vegetables in the right
bowl, nothing on the table, baskets not moved.

## 3. Things that cannot be undone
- Knocking a basket over / dragging it: never descend outside the bowls' inner region with a held toy; always lift to
  z >= 0.28 before moving sideways (`pick`/`place` do this). Keep grasp points >= 3 cm inside the rim radius.
- A fruit dropped onto the table near the colander: recoverable (pick from table). A vegetable dropped in the colander:
  recoverable but costs ~400 steps: double-check the identity (banana vs corn!) before each transfer.

## 4. Step budget (12000 total)
Camera check 450 · measurement 0 · 3 fruits x 450 = 1350 · optional vegetable moves 2 x 400 · home 60. Planned ≈ 2700.
Retries: at most 3 attempts per fruit. Stop repairing calibration after 2 attempts. Keep >= 600 steps for putting any
table vegetable back and going home. Always end with `park(robot)`.

## 5. What the world could not tell
- The side camera pose (±1 cm): Phase 0 checks it. The pad-offset model (green pads ~3 cm above the tool point) came
  from the simulated hand model.
- Toy heights, the right bowl floor height and toy friction/softness: watch `pick.descend_error_m` and `opening_m`.
- Whether the orange (~6.5 cm) fits in the 8 cm opening with the hand straight above: approach exactly centred
  (wrist refinement).
- How toys bounce in the colander: release ~7 cm above the rim (release_z 0.17).
