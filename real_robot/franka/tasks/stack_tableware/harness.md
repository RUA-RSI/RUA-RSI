# Harness: stack_tableware (Franka FR3, real robot)

Run every script from `/workspace` with `robot` defined. Side image 960x540: u (column, right) = base **+y**,
v (row, down) = base **+x** (toward the side camera); the robot enters from the TOP edge. Metres, base frame, table z = 0.
**The layout is new this episode: never use positions from `frames/`.** Read every pixel from `robot.observe()`.

## 1. Scene and goal
What the objects look like (from the t0 frame; counts/positions/stacking WILL differ):
- **Bowls**: upright, opening up, rim diameter ~0.155 m (~160-170 px wide in the side image), height ~0.065 m,
  colours teal / orange-red / amber-yellow. Nested 2-stack: a thin band of the lower bowl's colour under the upper
  bowl's rim (t0: teal-in-orange at px ~(210,145); orange-in-teal ~(510,255); single amber ~(680,115)).
  Rim height: 1 bowl 0.065, +~0.012-0.014 per extra nested bowl.
- **Cups**: UPSIDE DOWN (closed bottom up, small disc on top, open rim on the table), tapered, ~0.085 m at the foot,
  ~0.06 m at the top, ~0.10 m tall; colours white/off-white, teal, orange-red, yellow. A 2-stack (cup over cup) is
  ~0.13-0.14 m tall with a band of the lower cup's colour at its foot (t0: white over teal ~(410,100); orange ~(870,130);
  yellow ~(315,355); white ~(740,360)). +~0.035-0.04 per extra stacked cup.
- **White cups look like the table to every colour mask** (side and wrist): find them by eye and pass pixels/xy.
- t0 count: 5 bowls in 3 units, 5 cups in 4 units (expect different numbers now: count them from the image).

**Success** (contract.md): exactly one bowl stack holding every bowl, exactly one cup stack holding every cup,
both standing on the table, nothing fell off; cups are not inside the bowl stack. At the end: gripper open, arm at the
start posture (`robot.go_home()`). Colours, order and where the stacks stand do not matter.

## 2. Phases

### Phase 0: camera check (~550 steps)
```python
from library.skills.calibrate import camera_check
c = robot.observe()["cameras"]["side"]["calib"]; print(c["pos"])   # must not be None (station sets it)
r = camera_check(robot)
print({k: r.get(k) for k in ("n_found", "mean_err_px", "mean_offset_px", "refit", "fit", "residual_px_after")})
```
If `c["pos"]` is None: `robot.set_camera_pose("side", [0.82787,-0.00786,0.64012], [[0.018428,-0.945408,0.325369],[0.999826,0.018407,-0.003143],[-0.003017,0.32537,0.945582]])` (station-measured pose) first.
Probes 9 points (x 0.60-0.78, z 0.16-0.23); refits if mean error > 3 px. **Check**: `n_found >= 6`; either
`mean_err_px <= 3` (no refit) or `refit True` with `fit.rms_px < 3`, `fit.shift_m < 0.03`, residual_px_after < 3.
World: 6 found, refit rms 1.8 px. A probe over a tall stack, or at y ~ 0 (tips hidden behind the wrist camera), is
dropped as an outlier. If refit was rejected keep the measured pose (good to ~1 cm); the wrist looks fix xy anyway.
Sanity check by eye: with the arm over the table, `robot.world_to_pixel("side", robot.state()["eef_pos"])` should be
between the two green fingertip ends in the side image. If it is consistently 15-20 px off in v and no refit
happened, pass `refit_px=1.0`.

### Phase 1: measurement (~70 steps: go_home + looks)
```python
from library.skills.locate import scan_side, cup_from_side, bowl_from_side
robot.go_home()
for o in scan_side(robot)["objects"]: print(o["colour"], o["bbox"], "top", o["top"], "bottom", o["bottom"], "L", o["left"], "R", o["right"])
```
Look at the side image yourself (crop/zoom). List every UNIT (a single item or a stack) with kind and item count
(count colour bands). For each unit read pixels and convert:
- bowl unit: leftmost and rightmost rim points `bowl_from_side(robot, (uL,vL), (uR,vR), rim_h)` (rim_h 0.065 single,
  0.079 for 2, 0.093 for 3) -> `xy`, `rim_d` (should be 0.14-0.17; else the pixels are wrong).
- cup unit: highest point of its top disc and lowest point of its foot: `cup_from_side(robot, top_uv, bottom_uv)` -> `xy`.
  Its `top_h` is unreliable (+-3 cm): use nominal heights (single 0.10, 2-stack 0.135, 3-stack 0.17).
Side xy is good to ~1-3 cm (world: bowls came out 1.5-2 cm short in x). It is only used to aim the wrist camera.
**Check**: each xy in x 0.30-0.80, |y| < 0.55; `robot.world_to_pixel("side", [x, y, 0])` lands inside the object's foot.

### Phase 2: choose and wrist-measure the two targets (~150 steps each)
- **Bowl target** = the bowl unit with most bowls (tie: nearest (0.6, 0)).
- **Cup target** = the tallest cup unit whose TOP cup is coloured (the wrist colour mask cannot see white). Tie: nearest
  (0.55, 0). If every cup is white: pick one and measure its xy by eye in the wrist image (below).
- Target must have >= 0.12 m clear of all units that will stay, on its +-y sides (bowl grasp approach) and must not
  be within 0.05 m of the table edge.
```python
from library.skills.stack import measure_xy
tb = measure_xy(robot, BOWL_TARGET_XY, BOWL_TARGET_RIM_H); print(tb)
tc = measure_xy(robot, CUP_TARGET_XY, CUP_TARGET_TOP_H / 2); print(tc)   # cups: z_ref = half the unit height
```
**Check**: `found True`, last shift < 0.01 (first shift up to 0.03 is normal). Look at the wrist image: the unit is at
the image centre. These xy are used for every placement on that target (the target does not move).

### Phase 3: bowls (one call per bowl unit, ~450-600 steps each)
```python
from library.skills.stack import move_bowl
m = move_bowl(robot, SRC_XY, SRC_RIM_H, tb["xy"], RIM_H, n_held=N_IN_UNIT, direction=(0, -1))
print(m["placed"], m["pick"], m["refine"], m["steps"]); RIM_H = m.get("new_dst_rim_h", RIM_H)
```
Picks the whole unit by pinching its wall (one finger inside, one outside) on side `direction` and lowers it into
the target with the same grasp offset. **Use direction (0, -1) or (0, 1)** (fingers along base y): in the world this
held every time; from +-x it slipped 3 of 4 times. Choose the side without a neighbour within 0.12 m of the rim.
**Check**: `pick.holding True` with `pick.opening_m` ~0.003-0.008 (the wall); then in the side image: the source unit
is gone from its place and the target has one more rim band, upright and concentric. **Holding True does NOT mean it
arrived**: in the world (thin rigid wall segments) BOTH bowl units dropped in transit while reporting holding, so the
bowl carry is UNVERIFIED. On the real robot: after the pick, stop at z 0.28 and look; carry with
`segment_m=0.03`-style slow moves if it swings (robot.move_to(..., segment_m=0.03)); if it slips, try depth 0.035/0.045
(pads lower on the wall) and the other y side. Always look at the side image after every bowl move.

### Phase 4: cups (one call per cup, top cup first, ~450-550 steps each)
```python
from library.skills.stack import move_cup
m = move_cup(robot, SRC_XY, SRC_TOP_H, tc["xy"], TOP_H, refine=True)   # refine=False + your xy for a WHITE cup
print(m["placed"], m["pick"], m["src_xy_used"], m["steps"]); TOP_H = m.get("new_dst_top_h", TOP_H)
```
The source unit's top cup is grasped 3 cm below its top (opening ~0.065-0.072 when held) and lowered over the target
so its rim overlaps the target top by 3 cm. Start with TOP_H = target top (0.10 single). For a stack source,
SRC_TOP_H = the stack's top (0.135 for 2); after moving its top cup, the next one has top 0.10.
**Picking the top cup of a stack can lift the whole stack** (world: the white cup came up with the teal one nested in
it, and placing them as if one cup toppled the target). After the pick, look at the side image (arm at z 0.28): if
two cups hang from the fingers, place them together with `place_cup_on(robot, tc["xy"], TOP_H, held_h=0.135)`
(held_h = height of what hangs) and add 2 x nest step to TOP_H. Simpler: move a whole cup stack as one unit by
grasping its top cup, and use the stack as target when it is the tallest.
**White cup**: `wrist_refine` cannot see it. Move above it (`robot.move_to([x, y, 0.27])`), observe, read the cup's
centre pixel in the wrist image (centre of its outline, between the fingertips) and use
`robot.pixel_to_plane("wrist", u, v, 0.05)` for xy; then `move_cup(..., refine=False)` with that xy.
**Check**: `pick.holding True`, opening 0.06-0.075; after: side image shows the target one cup taller (foot band of the
new colour at the top part), upright; the source spot empty (or one cup shorter).

### Phase 5: finish (~80 steps)
```python
robot.open_gripper(); robot.go_home(); s = robot.state(); print(s["gripper_opening_m"], s["eef_pos"], s["steps_left"])
```
**Check**: opening ~0.08, eef ~(0.363, -0.008, 0.287); side image: exactly one bowl stack, one cup stack, nothing else.

## 3. When a check fails
- **Pick missed (holding False)**, cup: fingers closed on nothing, opening ~0.005. xy wrong by > 1 cm (white cup or
  wrong z_ref). Re-measure by eye in the wrist image (above), retry once (~300 steps). Bowl: re-run `measure_xy` on it
  with z_ref = rim height, try the other y side, or depth=0.035.
- **Dropped in transit** (holding was True, object is now somewhere else): find it in the side image. If upright,
  treat it as a new unit. If a cup lies on its side: grasp across its body at z ~0.03 with yaw perpendicular to its
  axis and set it down upright near the target is not possible top-down; set it down flat away from edges and report.
- **Cup landed tilted on the target edge** (world: happened when the target xy came from the side estimate, 2.6 cm
  off; on lift the open fingers dragged it away): prevent by ALWAYS using the wrist-measured target xy (Phase 2). If it
  happens: do not lift fast; open, lift 3 cm, look at the wrist image, then re-pick it as the top cup of the target.
- **Bowl tilted on the target rim**: re-pick it by its highest rim side (side image) and place again.
- **Camera check rms > 4 px**: a probe hidden; rerun with `points=[[x,y,z], ...]` (>= 8 cm apart, z >= 0.2, x 0.58-0.78).
- Irreversible: anything off the table. Keep carried objects over x 0.30-0.80, |y| < 0.5; travel at z 0.28;
  descend vertically only. Never put a cup into the bowl stack (it would break "one bowl stack").

## 4. Step budget (12000)
Camera check ~550, measurement ~70, targets ~300, each bowl unit ~550, each cup ~500, finish ~80.
t0 layout (2 bowl units + 5 cups to move... ~4 cup moves): ~4200. Stop repairing a unit after 2 failed retries.
When steps_left < 700: finish (open, home) whatever the state.

## 5. What the world could not tell (check on the real robot)
- Side camera pose: Phase 0. (In the simulator the side image's principal point was at the centre, 18 px off the
  calib's cy; the refit absorbed it. On the real camera the factory cy holds, so the refit should be small.)
- Whether the fin-ray pads hold a bowl wall: watch the FIRST bowl lift in the side image (arm at z 0.28) before
  carrying. If it slips: depth 0.035, then the other y side.
- Real cup nesting step (world ~0.035-0.04) and bowl nesting step (~0.013): read them from the side image after the
  first placement and update TOP_H / RIM_H.
- Fingertip/tool-point: set by the station touch test (~2 mm). Cup grasp 3 cm below the top: check opening 0.06-0.075.
