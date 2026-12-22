# Harness: cube_order on the real Franka (stage 2)

Read this first. Each phase is one short script. Run it, read the printout, look at the side image (and the wrist image
before grasps), then decide what to run next. The skills are in `library/skills/` (`calibrate`, `locate`, `plan`,
`grasp`, `vision`). `test_plan.py` runs these phases in order and is tested in my world (nominal and perturbed seeds 1-3).

## 1. Scene and goal

Side camera (960x540) stands opposite the robot. **Image left = base -y, image right = base +y, image top = toward the
robot (small x).** Six white paper cells in one row (v ≈ 178-308). Cubes ≈ 2.5 cm (assumed; check `opening_m`).

| cell (left→right) | side px (u,v) at t0 | est. centre xy (m), my guess pose | at t0 |
|---|---|---|---|
| 0 | (78, 247)  | (0.50, -0.38) | **purple** (very dark violet, rotated ~15-30°) |
| 1 | (230, 243) | (0.50, -0.23) | **red** |
| 2 | (376, 244) | (0.50, -0.08) | **empty** (buffer) |
| 3 | (522, 243) | (0.50, 0.07)  | **blue** (axis-aligned) |
| 4 | (680, 242) | (0.50, 0.23)  | **yellow** |
| 5 | (856, 243) | (0.51, 0.41)  | **green** (dark green, rotated ~25°) |

- Positions come from my camera-pose guess (cells measured 13.5 x 10.4 cm, long side along x, which fits quarter-letter
  paper). Scale may be off by 10-20 %. **Trust only positions measured after calibration.**
- **Purple vs blue** (both dark): purple median RGB ≈ (30,32,50), red/blue ≈ 0.6. Blue ≈ (10,35,67), red/blue ≈ 0.15.
  `vision.colour_masks` uses r > 0.35·b → purple, plus v < 105, because the bluish-white paper was being read as
  purple (that bug is fixed). If the occupancy ever shows two blues, no purple, or purple on cell 1, crop the image
  and decide by eye before moving anything.
- **Target**: left to right in the side image red, yellow, green, blue, purple. Any one cell may stay empty.
- **Minimum plan (BFS, 4 moves)**: yellow 4→2, blue 3→4, green 5→3, purple 0→5. Final `[_, R, Y, G, B, P]`.
  4 is the lower bound (4 cubes must change cell). Red is never touched. Every extra pick is an extra move and fails
  "minimum moves". Never pick a cube to test something, and never re-place a cube that is inside its cell.
- **Success** (`contract.md`): the side image shows R,Y,G,B,P left→right, each upright and inside its own cell,
  exactly 4 moves, gripper open, arm at its **start posture q0** (recorded in phase 0).

## 2. Phases

Header for every script (paste it). Values printed by earlier phases are pasted into later scripts.
```python
import math
from library.skills.calibrate import calibrate_side, grid_points
from library.skills.locate import locate_cells, cubes_in_cells
from library.skills.plan import plan_moves
from library.skills.grasp import move_cube, wrist_inspect
CUBE = 0.025
TARGET = ["red", "yellow", "green", "blue", "purple"]
```

### Phase 0: look (0 steps)
```python
o = robot.observe(); st = robot.state()
print(st["eef_pos"], st["yaw"], st["joints"], st["gripper_opening_m"], st["steps_left"])
print(o["cameras"]["side"]["calib"]["pos"])
```
Check: **write down `joints` = q0, the start posture.** The task ends there. The t0 wrist frame shows the table
and the far cells, and also the robot base below the fingers, so the start posture may NOT be home. Whatever q0 is, the
last phase returns with `robot.move_joints(q0)`. The side image should look like `frames/side_t0.png`.

### Phase 1: calibrate the side camera (≈ 580 steps including go_home)
```python
GUESS_POS = [0.7687, 0.0224, 0.6384]
GUESS_ROT = [[0.010307, -0.947186, 0.320519], [0.999929, 0.00782, -0.009045], [0.006061, 0.32059, 0.947199]]
pts = grid_points((0.46, 0.66), (-0.30, 0.30), [0.07, 0.14], nx=3, ny=3)   # 18 points, >= 4 cm above cube tops
cal = calibrate_side(robot, GUESS_POS, GUESS_ROT, pts)                    # yaw=pi/2: fingers left/right in side view
robot.go_home()
print({k: cal.get(k) for k in ("ok","rms_px","max_px","per_point_px","guess_err_px","missing","dropped","pos","rot")})
```
How it works: it records a reference side image, moves the tool point to 18 known points, and finds both fingers each
time (pixels that turned green/yellow compared with the reference). It uses the midpoint of the two fingertips, fits
the pose with `robot.fit_camera_pose`, drops outliers, and sets the fitted pose.
**Check** (all must hold):
- `ok` True, `rms_px` < 10 (world: 4.2-9.8 px), ≥ 12 points used (`missing` + `dropped` ≤ 6). In the world the
  points that went missing or were dropped were the far ones (x 0.46 or 0.66 at z 0.14 near the image edge). That is normal.
- `pos` within ~10 cm of the guess (world fits: 0.73-0.78, -0.04..0.04, 0.63-0.65). Rot column 0 ≈ (0, 1, 0).
  `guess_err_px` shows how far off the guess was (tens of px is normal).
- Sanity: in phase 2 the cell centres should come out at x ≈ 0.49-0.52 and evenly spaced ~0.15 m in y.
**If it fails**:
- Many `missing` or `rms_px` > 10: the fingers are hidden by the hand or leave the image. Re-run with points pulled
  inward: `grid_points((0.48, 0.64), (-0.25, 0.25), [0.07, 0.12], 3, 3)`, using the last fitted `pos`/`rot` as the
  guess (≈ 500 steps). Look at a side image with the arm at one point: are both green fingertips visible?
- One detection far off (one `per_point_px` much bigger than the rest): it is dropped automatically. If not, rerun.
- Never accept a pose with rms > 15 px. Nothing below works without a calibration.
- Blind spot: the fit cannot see a constant offset between the detected finger feature and the tool point, so measured
  x can be ~1 cm off. That is why grasps close roughly along x, and why the wrist check exists. y (image u) is
  the accurate direction.

**The calibration persists within the session.** At the start of every later script, check that
`robot.observe()["cameras"]["side"]["calib"]["pos"]` is not None. If it is None, call `robot.set_camera_pose("side", POS, ROT)`
with the printed `pos`/`rot`.

### Phase 2: measure cells and cubes, plan (0 steps; arm must be home, out of the side view)
```python
cells = locate_cells(robot, n_cells=6)
print(cells["ok"], cells["n_found"]); [print(i, c["xy"], c["size_xy"], c["px"]) for i, c in enumerate(cells["cells"])]
sc = cubes_in_cells(robot, cells["cells"], CUBE)
print(sc["occupancy"], "outside:", sc["outside"]); [print(k, v) for k, v in sc["cubes"].items()]
print(plan_moves(sc["occupancy"], TARGET))
```
**Check**: 6 cells sorted by image u, all about the same size (blobs of very different size are rejected
automatically, e.g. white things at the image bottom). Occupancy must be `['purple','red',None,'blue','yellow','green']`
and the plan `[('yellow',4,2),('blue',3,4),('green',5,3),('purple',0,5)]`. Each cube's `xyz` should be within ~2 cm of
its cell centre, with `edge_m` > 0.
**Copy into later scripts**: `CELLS = [c["xy"] for c in cells["cells"]]` and `SIZES = [c["size_xy"] for c in cells["cells"]]`.
**If it fails**:
- n_found ≠ 6: the arm is in view, or the lighting changed. Run `robot.go_home()` and retry. If papers merged, build the
  cells by hand (`cells = [{"xy": [...], "size_xy": [0.135, 0.104]}, ...]`) from the printed values or the table above.
- Wrong colours: look at `sc["counts"]` (pixel counts per colour per cell) and crop the image. Decide by eye, then call
  `plan_moves` with the corrected list.

### Phases 3-6: one move each (≈ 240-310 steps each; ≈ 420 when a wrist recheck plus retry happens)
For each `(colour, src, dst)` of the plan, in order:
```python
CELLS = [...]; SIZES = [...]                 # from phase 2
colour, src, dst = "yellow", 4, 2            # then ("blue",3,4), ("green",5,3), ("purple",0,5)
cells = [{"xy": c, "size_xy": s} for c, s in zip(CELLS, SIZES)]
sc = cubes_in_cells(robot, cells, CUBE)
c = sc["cubes"][colour]; assert c["cell"] == src and sc["occupancy"][dst] is None, (sc["occupancy"])
r = move_cube(robot, colour, c["xyz"], CELLS[dst], CUBE, side_yaw=c["yaw_side"])
print({k: r.get(k) for k in ("ok","picked","attempts","grasp_xyz","grasp_yaw","wrist_disagrees","used_wrist")}, r.get("wrist"), r.get("wrist_recheck"), r.get("pick"))
robot.go_home()
after = cubes_in_cells(robot, cells, CUBE)
print(after["occupancy"], "outside:", after["outside"], {k: v["edge_m"] for k, v in after["cubes"].items()}, robot.state()["steps_used"])
```
How `move_cube` works:
1. It hovers 20 cm above the side estimate and finds the colour blob in the wrist camera.
2. If side and wrist agree within 1.5 cm, it grasps half-way between them.
3. If they disagree, it hovers over the wrist estimate and looks again. If the cube is then within 1 cm of where the
   wrist said, it grasps at the wrist estimate (`used_wrist` True).
4. Grasp yaw: the cube face closest to 0 (fingers close along base x). It descends to mid-height (≥ 1.2 cm), closes,
   lifts 10 cm and checks that it is holding. A miss gets one more inspect and retry.
5. It places at the cell centre 4 mm above the table, opens, and lifts.

**Before the first grasp of the dark purple cube** (and any time `wrist_disagrees`), it is worth an extra 0-step look:
after `wrist_inspect(robot, c["xyz"], "purple", CUBE)`, view `robot.observe()["cameras"]["wrist"]["rgb"]`. Is the
cube visible, and centred between the fingers? This costs ≈ 40 steps of motion, not a move.
**Check**:
- `ok` True, `picked` True.
- `pick.opening_m` ≈ the cube width minus the pad squeeze (world: 0.022 for a 2.5 cm cube). ≈ 0.01 or less means the
  cube was caught on an edge or corner. Look at the side image after the place: it may be tilted.
- `after["occupancy"]` equals the expected state (after yellow: `['purple','red','yellow','blue',None,'green']`),
  `outside` is empty, and the moved cube's `edge_m` > 0.01.
- In the side image: the cube is upright and inside the paper.
**If it fails**:
- `picked` False after 2 attempts, cube still in src: rerun this phase (it re-measures). A failed grasp is not a move,
  since the cube never left its cell. Do not drag it out of the cell. If `wrist_disagrees` with no `used_wrist`, look
  at the wrist image and pass a corrected xyz (e.g. `r["wrist"]["xyz_wrist"]`).
- Cube dropped on the way (`outside` non-empty, or the colour is missing from occupancy): find it in the side image,
  pick it from where it lies (`robot.pixel_to_plane("side", u, v, 0.0125)`), and place it on `dst`. This costs a move,
  but it cannot be avoided.
- Cube on a cell edge (`edge_m` < 0.005) or tilted: judge from the side image. Re-place it only if it is really outside
  the rectangle or not upright (this costs a move, but a cube outside its cell fails the task outright).
- `move_to` returned `reached` False or `rejected`: the pose was unreachable. y = ±0.41 at x 0.5 was reachable in the world.
- A cube on the wrong cell cannot be undone without extra moves. The `assert` above checks src and dst before each
  move: never skip it.

### Phase 7: final check and park (≈ 30-60 steps)
```python
Q0 = [...]                                        # joints printed in phase 0
robot.open_gripper(); robot.go_home()             # arm out of the side view
sc = cubes_in_cells(robot, cells, CUBE)
print(sc["occupancy"], [c for c in sc["occupancy"] if c] == TARGET)
robot.move_joints(Q0)                             # back to the start posture (skip if Q0 == home)
st = robot.state(); print(st["gripper_opening_m"], st["joints"], st["eef_pos"])
```
**Check**: occupancy `[None,'red','yellow','green','blue','purple']`, True, opening ≈ 0.08,
joints ≈ Q0. Look at the side image yourself: it must read R,Y,G,B,P from left to right.

## 3. Step budget (12000)

| phase | world steps | stop repairing after |
|---|---|---|
| 0 look | 0 | |
| 1 calibrate (+home) | ≈ 580 | 2 reruns (≈ 1700 total) |
| 2 measure | 0 | |
| 3-6 moves | ≈ 240-310 each (≈ 1100), ≈ 420 with a recheck | 3 grasp retries per cube |
| 7 final | ≈ 30 | |
| total | ≈ 1700-1800 | always keep ≥ 500 steps for the final move_joints(Q0) and the check |

## 4. What my world could not tell (check on the real robot)

- **Side camera pose**: my world renders ~35 px lower/higher than my guess even unperturbed, and the calibration
  absorbed it every time (rms 4-10 px). Trust only a fitted pose with rms < 10 px.
- **Dark purple cube**: in the side view its shadowed faces merge with its shadow. In the world, its side estimate was
  the worst (1.5-2 cm off in y), which is why the wrist recheck exists. Watch `wrist_disagrees` / `used_wrist` for purple.
- **Finger appearance**: the real fingertips are green fin-ray with yellow mounts and black foam pads. The detector uses
  changed green+yellow pixels from both fingers. Check one calibration image by eye if rms is high.
- **Fingertip length / tool point** (±1-2 cm along z): grasps go to cube mid-height, but at least 1.2 cm. If the pads hit
  the table (`reached_down` False) or the cube falls when lifted (caught at its top edge), pass
  `move_cube(..., grasp_z=...)`: 0.02 if the pads hit the table, 0.008 is the floor.
- **Cube size** (2.5 cm assumed): `pick.opening_m` after a grasp ≈ the cube width. Change CUBE if it is off by > 4 mm.
- **Colours under real light**: the thresholds come from the real t0 frame and give the right occupancy there
  (verified). Still check the printout.
- **Start posture**: unknown. Record Q0 in phase 0 and return to it at the end.
