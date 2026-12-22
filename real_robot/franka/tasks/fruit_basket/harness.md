# Harness: fruit_basket (Franka FR3, side + wrist camera, no depth)

Read this first. Run each phase as a short script, print the returned dict, then LOOK at the side (and wrist)
image before the next phase. All positions: robot base frame, metres, table top z = 0.
Side image (960x540): the robot comes in from the TOP; image right = base +y (robot's left), image down = base +x (away
from the robot). The left basket in the image is at base y < 0.
`test_plan.py` is the whole plan as one script (it ran in the simulated world); below it is split into phases.

Common header for every phase script:
```python
import math, json
from library.skills.calibrate import calibrate_side
from library.skills.scene import find_toys
from library.skills.task import transfer_object
from library.skills.manip import park, pick, place, travel
from library.skills.verify import basket_report
MEAS_POS = [0.82787, -0.00786, 0.64012]
MEAS_ROT = [[0.018428,-0.945408,0.325369],[0.999826,0.018407,-0.003143],[-0.003017,0.32537,0.945582]]
BOWL = (0.589, 0.210)        # right basket = SOURCE (solid bowl), rim radius ~0.15, rim z ~0.10 (assumed)
COLANDER = (0.581, -0.183)   # left basket = DESTINATION (perforated colander), rim radius ~0.15
WALLS = (0.589, 0.210, 0.095, 0.150, 0.10)   # bowl (cx, cy, floor radius, rim radius, rim z) for the finger/wall check
GRASP = {"banana": (0.03, 0.025), "orange": (0.04, 0.035), "mango": (0.04, 0.035)}   # (z_mid, grasp_z) defaults
MAXOPEN = {"banana": 0.06, "orange": 0.08, "mango": 0.08}
```

## 1. Scene and goal
| object | role | how to recognise (side image) | t0 pixel (side_t0.png) | est. (t0 layout) | size (m) |
|---|---|---|---|---|---|
| colander (left basket) | DESTINATION, fixed | blue, perforated grid, conical, left half | centre ~(280,225) | rim centre (0.581, -0.183), radius ~0.15 | ±1 cm xy, rim z 0.10 ±2 cm |
| solid bowl (right basket) | SOURCE, fixed | blue, solid, right half | centre ~(735,225) | rim centre (0.589, 0.210), radius ~0.155 | ±1 cm xy |
| banana | FRUIT -> colander | saturated yellow RGB~(185,145,0): blue ≈ 0; smooth, curved crescent, pointed tips | (665,225) | (0.56, 0.17) | 0.18 x 0.035 |
| orange (tangerine) | FRUIT -> colander | ONE uniform deep orange ~(164,72,17), round, dark stem dot | (745,213) | (0.55, 0.245) | Ø 0.065 |
| mango | FRUIT -> colander | oval, red-orange ~(161,66,23) at one end grading to yellow ~(165,129,37) | (760,295) | (0.63, 0.25) | 0.12 x 0.065 |
| corn | vegetable, stays | PALE cream yellow ~(179,147,65): blue clearly > 0; kernel bumps, straight, blunt | (645,180) | | 0.15 x 0.045 |
| eggplant | vegetable, stays | very dark purple ~(24,21,39), glossy, green stem | (795,200) | | 0.15 x 0.05 |
| napa cabbage | vegetable, stays | pale translucent mint green ~(74,150,117), ribbed leaves | (675,275) | | 0.125 x 0.065 |

**The toys' layout inside the right bowl is random in every episode: never use the t0 pixels/xyz of the toys.**
Find them again in the live side image (`find_toys`, then confirm by eye). Basket positions are fixed.
Telling similar colours apart: banana vs corn: banana = deep yellow with ~no blue, smooth, curved; corn = paler,
bumpy texture, straight, thicker. Orange vs mango: SAME red-orange; the orange is round and uniform, the mango is
longer and has a yellow end (`find_toys` gives `mango_score`: mango ~0.23, orange ~0.13 on the real t0 photo).
Heights (no depth, estimated): bowl floor ~z 0.01; a toy lying on the floor has its visible top-centre at z ≈ 0.03-0.05;
a toy lying ON another toy: +0.04. `transfer_object` measures the height from two wrist views (`wrist3d`) and uses it
when the two rays agree.

**Success contract** (contract.md): banana, orange and mango inside the colander; corn, eggplant and cabbage inside the
right bowl (none on the table, none in the colander); neither basket moved or tipped; gripper open; arm at home
(`park(robot)` as the very last command).

## 2. Phases

### Phase 0: camera check (~600 steps)
```python
r = calibrate_side(robot, MEAS_POS, MEAS_ROT)
print(json.dumps({k: r[k] for k in r if k not in ("uv", "xyz", "rot", "pos")}))
```
Check: `n_seen` >= 6. `median_before_px` <= 8 -> pose fine, no refit (in the world the fingertip-feature model
itself has ~5-7 px median error with an exact camera; single points up to ~15 px near the image edge). If `refit`
is True: `fit_rms_px` < 6 and `err_after_px` mostly < 7. Robot back home.
The calibration points over the full right bowl are >= 0.25 m high (a lower pass knocked a toy out in the world).
If it fails:
- `n_seen` < 6: pads not detected (hidden by the arm, lighting). Look at the side image; retry once with
  `points=` other positions (z >= 0.16 over the colander / gap y < 0.05, z >= 0.25 over the bowl, x 0.45-0.62).
- refit with `fit_rms_px` > 8, or `pos_now` moved more than ~3 cm from MEAS_POS: a detection is wrong. Re-run once;
  if still bad, `robot.set_camera_pose("side", MEAS_POS, MEAS_ROT)` and rely on the wrist refinement (2-4 mm).

### Phase 1: measurement (0 steps)
```python
f = find_toys(robot, BOWL, 0.14)
for k, e in f["toys"].items(): print(k, e)
print(f["counts"])
print(basket_report(robot, BOWL, COLANDER))
```
Check against the side image yourself: every one of the six toys found, its `pixel` really on that toy, `length_m`
/`width_m` roughly the sizes above (a toy partly under another is shorter). Orange vs mango: is the `orange` pixel on
the round uniform one? If not, swap them. Banana vs corn: is the `banana` pixel on the smooth deep-yellow one?
If a toy is missing or wrong, read a seed pixel (u, v) on it from the image yourself (well inside the toy, on its
identifying colour; on the mango use its red part) and use that seed below. Note which toys lie ON which.

### Phases 2-4: one fruit per phase (~600-750 steps each)
Order: the fruit that is most visible / on top first (in the world: largest `n_px`). If a VEGETABLE lies on top of a
fruit, first run Phase V. **Re-run `find_toys` before every fruit** (toys shift when a neighbour is removed).
```python
k = "orange"                      # the fruit for this phase
f = find_toys(robot, BOWL, 0.14)["toys"]
seed = f[k]["pixel"]              # or your own (u, v) if find_toys is wrong
zm, gz = GRASP[k]
t = transfer_object(robot, seed_uv=seed, z_mid=zm, grasp_z=gz, dest_xyz=(COLANDER[0], COLANDER[1], 0), release_z=0.15,
                    region=(BOWL[0], BOWL[1], 0.12), walls=WALLS, max_opening=MAXOPEN[k], round_obj=(k == "orange"))
print({x: t.get(x) for x in ("used_xyz", "used_yaw", "ok", "refused", "z_mid", "grasp_z", "wrist3d")}, t["pick"], t["place"])
print(basket_report(robot, BOWL, COLANDER))
```
Check: `ok` True, `pick.holding` True with `pick.opening_m` 0.02-0.075 (banana ~0.03, orange/mango ~0.055-0.065);
then the side image (and `basket_report`) shows the fruit in the colander, no vegetable moved out of the bowl,
nothing new on the table, both baskets where they were.
If it fails (world tests showed all of these):
- `refused: "fingers would hit the basket wall"` (fruit against the bowl wall, no motion was made): re-run the same
  call with `strict_walls=False, region=(BOWL[0], BOWL[1], 0.13)` (grasps 1.5 cm higher; pick() opens again if it
  closed on the thin wall). Watch the bowl in the side image after: if it shifted, stop grasping near that wall.
- `pick.thin_grasp` True (fingers closed to < 1.5 cm: nothing / a rim): missed, it opened before lifting. Re-run
  (fresh `find_toys`). A second miss: pass `yaw=` rotated by pi/2 (orange: any yaw), or `use_wrist=False`.
- `pick.slipped_on_lift` True (held at the close, lost during the lift; seen in the world when the grasp was high on a
  stacked/round toy): look where it fell (still in the bowl usually), re-run; if `wrist3d` gave a high z_mid (> 0.07)
  and it slipped, pass `measure_height=False` and `grasp_z` ~1 cm lower than the last `grasp_z`.
- `pick.wide_grasp` True: the fingers closed on two toys; it released. Re-seed more centrally on the fruit.
- `pick.descend_error_m` > 0.015 with holding False: the fingers sat on another toy. Retry; if it repeats, move the
  toy on top first (Phase V).
- `ok` True but the fruit is NOT in the colander (bounced out onto the table, seen in the world): pick it from the
  table as below and use `release_z=0.13`.
- `ok` False after holding (dropped on the way): find it in the side image. In the colander: fine. On the table:
  pick it from the table (`transfer_object` with `region=None, walls=None, z_mid` = half its thickness,
  `grasp_z` = 0.6 * thickness, `measure_height=False`).
- A vegetable came along or fell into the colander: take it back right away (`transfer_object` with its seed in the
  colander, `dest_xyz=(BOWL[0], BOWL[1], 0), release_z=0.15, region=(COLANDER[0], COLANDER[1], 0.12)`,
  `walls=(0.581, -0.183, 0.075, 0.145, 0.10)`).
- `find_toys` misses a fruit that you can see: give your own seed pixel; if it is hidden under a vegetable: Phase V.

### Phase V (only if needed): move a vegetable out of the way (~650 steps)
Put it at a free spot INSIDE the right bowl if there is one (`dest_xyz` = that spot, `release_z=0.15`), else on the
table at TABLE_SPOT = (0.33, 0.45, 0) (robot's left, clear of both baskets), `release_z=0.08`. Same
`transfer_object` call as above with the vegetable's seed (z_mid 0.04, grasp_z 0.035; corn/eggplant max_opening 0.07,
cabbage 0.08). A vegetable on the table MUST go back into the right bowl before the end: seed it on the table,
`z_mid` = 0.025, `grasp_z` = 0.02, `region=None, walls=None, measure_height=False`, dest BOWL, release_z 0.15.

### Phase 5: final check and home (~60 steps)
```python
print(park(robot))
print(basket_report(robot, BOWL, COLANDER))
```
Check: gripper 0 (open), eef ≈ (0.36, 0.0, 0.29); side image: three fruits in the colander, three vegetables in the
right bowl, nothing on the table, baskets in place. If something is wrong and >= 900 steps are left, fix it (Phases
2-4 / V) and park again. The episode must END with `park(robot)`.

## 3. Things that cannot be undone
- Tipping/dragging a basket: never descend outside a basket's inner region; `transfer_object` lifts to 0.30 before
  moving sideways and refuses grasps whose fingers would hit the bowl wall. Use `strict_walls=False` only as the
  documented retry, and look at the bowl afterwards.
- Knocking toys out of the bowl: keep the hand >= 0.25 m above the bowl when passing over it (all skills do).
- A vegetable dropped in the colander: recoverable (~650 steps). Before each transfer CHECK the identity of the seed
  in the image (banana vs corn, orange vs mango doesn't matter for the goal - both are fruits - but corn vs banana does).

## 4. Step budget (12000 total)
Camera check 600 · measurement 0 · 3 fruits x ~700 = 2100 · final park 60 -> ~2800 planned (world runs: 2600-3300
without retries, 4200-5000 with 3-4 retries). Retries: at most 4 attempts per fruit; calibration at most 2 runs.
Always keep >= 900 steps for putting a vegetable back and `park(robot)`. Stop repairing at steps_left < 900: park.

## 5. What the world could not tell
- The side camera pose (±1 cm): Phase 0 checks it. The fingertip-feature model (`PAD_OFFSET`) came from the station's
  hand model in the world: its median error is ~5-7 px even with the exact pose, so do not refit for errors below ~8 px.
- The bowl's floor radius / wall slope and rim height (assumed floor r 0.095, rim r 0.15, rim z 0.10): the wall check
  depends on it. If grasps near the wall are refused although the side image shows room, the wall estimate is too tight.
- Toy heights and the pile: watch `wrist3d` (z, `ray_gap_m`), `pick.reached_z`, `descend_error_m`, `opening_m`.
- `find_toys` colour thresholds were checked on the real t0 photo (all six found, orange/mango told apart) but lighting
  changes and occlusion can break them: confirm by eye every time.
- Soft/real toy friction: the world's toys are smooth primitives that slip more; on the real robot slips should be rarer.
- How toys bounce in the colander: in the world a mango released at tool z 0.17 bounced out onto the table, so fruits
  are released at tool z 0.15 (fruit bottom ~ at the rim) over the colander centre. After EVERY place, check the side
  image for a fruit on the table next to the colander (then: pick it from the table, see Phases 2-4) and lower
  release_z to 0.13 for the rest.
