# Harness: cube_order on the real Franka (stage 2)

Read this first. Each phase = one short script; run it, read the printout, look at the side camera, then decide.
Skills live in `library/skills/` (`calibrate`, `locate`, `plan`, `grasp`, `vision`). All tested end-to-end in my world
(`test_plan.py` = these phases in order; 4/4 worlds incl. perturbed cameras/objects succeeded in ~1750 steps).

## 1. Scene and goal

Side camera (960x540) stands opposite the robot: **image left = base -y, image right = base +y, image top = toward the
robot (small x)**. Six white paper cells in one row across the image (v ≈ 178-304), cubes ≈ 2.5 cm.

| cell (left→right) | side px (u,v) at t0 | est. centre xy (m) | at t0 |
|---|---|---|---|
| 0 | (80, 243)  | (0.50, -0.38) | **purple** cube (very dark violet; rotated ~30°) |
| 1 | (229, 243) | (0.50, -0.23) | **red** |
| 2 | (376, 244) | (0.50, -0.08) | **empty** |
| 3 | (522, 244) | (0.50, 0.07)  | **blue** (axis-aligned) |
| 4 | (680, 242) | (0.50, 0.23)  | **yellow** (rotated ~10°) |
| 5 | (851, 241) | (0.50, 0.40)  | **green** (dark green; rotated ~-30°) |

- Positions are from my own camera-pose estimate (assumes the paper is 10.5 cm wide; cells fitted 13.6 x 10.5 cm,
  long side along x). Scale may be off by 10-20 %: **trust only positions measured after calibration**.
- Purple vs blue: both dark. Purple has red ≈ 0.6 x blue (median RGB 31,32,49); blue has red ≈ 0.15 x blue (10,35,68).
  `vision.colour_masks` uses exactly this (r > 0.35 b → purple). If the occupancy printout ever says two blues or no
  purple, look at the crop yourself before moving anything.
- **Target**: reading left to right in the side image: red, yellow, green, blue, purple (one cell left empty, any).
- **Minimum plan (BFS, 4 moves)**: yellow 4→2, blue 3→4, green 5→3, purple 0→5 → final `[_, R, Y, G, B, P]`.
  4 is the lower bound (4 cubes must change cell). Red is never touched. Any extra pick/place = extra move = failure of
  "minimum moves": never pick a cube "to test", never re-place a cube unless it is outside its cell.
- **Success contract** (`contract.md`): at the end the side image shows R,Y,G,B,P left→right, each cube upright and
  inside its own cell, exactly 4 moves used, gripper open, arm at its start posture (home).

## 2. Phases

Every script starts with the same header (paste it). Values printed by earlier phases are pasted into later scripts.

```python
from library.skills.calibrate import calibrate_side, grid_points
from library.skills.locate import locate_cells, cubes_in_cells
from library.skills.plan import plan_moves
from library.skills.grasp import move_cube, wrist_inspect
CUBE = 0.025
TARGET = ["red", "yellow", "green", "blue", "purple"]
```

### Phase 0 — look (0 steps)
```python
o = robot.observe(); st = robot.state()
print(st["eef_pos"], st["yaw"], st["joints"], st["gripper_opening_m"], st["steps_left"])
print(o["cameras"]["side"]["calib"]["pos"])
```
Check: note `joints` = **start posture q0** (expect ≈ home `[0,-0.628,0,-2.513,0,1.885,0.785]`, tool ≈ (0.36,0,0.33)).
Side image should look like `frames/side_t0.png`. If the arm is not at home, run `robot.go_home()` (≈60 steps) and at
the very end return with `robot.move_joints(q0)`.

### Phase 1 — calibrate the side camera (≈ 450 steps)
```python
GUESS_POS = [0.7687, 0.0224, 0.6384]
GUESS_ROT = [[0.010307, -0.947186, 0.320519], [0.999929, 0.00782, -0.009045], [0.006061, 0.32059, 0.947199]]
pts = grid_points((0.46, 0.66), (-0.30, 0.30), [0.07, 0.14], nx=3, ny=3)   # 18 points, all >= 4 cm above cube tops
cal = calibrate_side(robot, GUESS_POS, GUESS_ROT, pts)                    # yaw=pi/2: fingers left/right in side view
robot.go_home()
print({k: cal.get(k) for k in ("ok","rms_px","max_px","per_point_px","guess_err_px","missing","dropped","pos","rot")})
```
What it does: moves the tool point to 18 known points, finds both fingers in the side image (difference to a
reference image, green/yellow pixels that were not green/yellow before), uses the midpoint of the two finger tips,
fits the pose with `robot.fit_camera_pose`, drops outliers, sets the fitted pose.
**Check** (all must hold):
- `ok` True, `rms_px` < 10 (world: 6-7.5 px), ≥ 12 points used (`missing` + `dropped` ≤ 6).
- `pos` within ~10 cm of the guess, rot column 0 ≈ (0, 1, 0) (image right = +y). `guess_err_px` tells how far my guess
  was (world: 25-85 px); a few hundred px means the guess was badly off — still fine if rms is small.
- Sanity: `robot.world_to_pixel("side", [x, y, 0])` of a cell corner from phase 2 should land on the paper corner.
**If it fails**:
- `missing` many / `rms_px` > 10: fingers hidden by the hand or leaving the image (top edge ≈ x 0.40 at z 0.1). Re-run
  with points pulled inward: `grid_points((0.48, 0.64), (-0.25, 0.25), [0.07, 0.12], 3, 3)` and the last fitted
  `pos`/`rot` as guess (≈ 450 steps). Look at one side image with the arm at a point: are both green fingers visible?
- One detection far off (per_point_px ≫ others): it's dropped automatically; if not, rerun.
- Never accept a pose with rms > 15 px; without calibration nothing below works.
- Known blind spot: the fit cannot see a constant offset between the detected finger feature and the tool point
  (it moves the camera instead). Consequence: measured x can be off by ~1 cm. This is why grasps close along x (tolerant)
  and why the wrist check exists. y (image u) is the accurate direction.

**Calibration persists inside the robot session** (`set_camera_pose`). At the start of every later script check
`robot.observe()["cameras"]["side"]["calib"]["pos"]` is not None; if it is None, call
`robot.set_camera_pose("side", POS, ROT)` with the printed `pos`/`rot`.

### Phase 2 — measure cells and cubes, plan (≈ 0 steps; arm must be home)
```python
cells = locate_cells(robot, n_cells=6)
print(cells["ok"], cells["n_found"]); [print(i, c["xy"], c["size_xy"], c["px"]) for i, c in enumerate(cells["cells"])]
sc = cubes_in_cells(robot, cells["cells"], CUBE)
print(sc["occupancy"], "outside:", sc["outside"]); [print(k, v) for k, v in sc["cubes"].items()]
print(plan_moves(sc["occupancy"], TARGET))
```
**Check**: 6 cells, sorted by image u, centres ≈ the table above (± 3 cm), sizes ≈ equal (world: 0.12 x 0.096 —
consistent with each other is what matters). Occupancy must be `['purple','red',None,'blue','yellow','green']`
and the plan `[('yellow',4,2),('blue',3,4),('green',5,3),('purple',0,5)]`. Each cube's `xyz` should be within ~2 cm of
its cell centre and `edge_m` > 0.
**Copy into later scripts**: `CELLS = [c["xy"] for c in cells["cells"]]` and `SIZES`.
**If it fails**: n_found ≠ 6 → arm not home / lighting; papers merged → pass the expected cells by hand
(`cells = [{"xy": [...], "size_xy": [0.12, 0.096]}, ...]` from the printed ones / table above). Occupancy wrong colour →
look at the crops (`counts` per cell gives pixel counts per colour); decide by eye, then plan with the corrected list.

### Phases 3-6 — one move each (≈ 250-310 steps each)
For each `(colour, src, dst)` of the plan, in order:
```python
CELLS = [...]  # from phase 2
SIZES = [...]
colour, src, dst = "yellow", 4, 2            # then ("blue",3,4), ("green",5,3), ("purple",0,5)
cells = [{"xy": c, "size_xy": s} for c, s in zip(CELLS, SIZES)]
sc = cubes_in_cells(robot, cells, CUBE)
c = sc["cubes"][colour]; assert c["cell"] == src and sc["occupancy"][dst] is None, (sc["occupancy"])
r = move_cube(robot, colour, c["xyz"], CELLS[dst], CUBE, side_yaw=c["yaw_side"])
print({k: r.get(k) for k in ("ok","picked","attempts","grasp_xyz","grasp_yaw","wrist_disagrees")}, r.get("wrist"), r.get("pick"))
robot.go_home()
after = cubes_in_cells(robot, cells, CUBE)
print(after["occupancy"], "outside:", after["outside"], {k: v["edge_m"] for k, v in after["cubes"].items()}, robot.state()["steps_used"])
```
What `move_cube` does: hovers 20 cm above the cube, wrist camera finds the colour blob → cube centre and yaw; grasp at
side estimate nudged half-way toward the wrist estimate (only if they agree within 1.5 cm); grasp yaw = cube face
closest to 0 (fingers close along base x); descend to mid-height (≥ 1.2 cm), close, lift 10 cm, check holding; if
missed, re-inspect and retry once; then place at the cell centre 4 mm above the table, open, lift.
**Check**: `ok` True, `picked` True, `pick.opening_m` ≈ cube width minus pad squeeze (world: 0.022 for 2.5 cm; ≈0 = empty), `after["occupancy"]` equals
the expected state (after yellow: `['purple','red','yellow','blue',None,'green']`), `outside` empty, the moved cube's
`edge_m` > 0.01. Look at the side image: cube upright, inside the paper.
**If it fails**:
- `picked` False after 2 attempts (cube still in src): cube is still there, maybe pushed. Rerun this phase (it
  re-measures). If `wrist_disagrees` True, look at the wrist image: is the cube between the fingers? If the side
  estimate is off in x, pass `c["xyz"]` corrected with `r["wrist"]["xyz_wrist"]`. A failed grasp is not a move
  (the cube never left its cell) — but don't drag it out of the cell.
- Cube dropped on the way (`outside` non-empty or occupancy has no such colour): find it in the side image; pick it
  from where it lies (`pixel_to_plane("side", u, v, 0.0125)`) and place it on `dst`. This costs a move — unavoidable.
- Cube placed on a cell edge (`edge_m` < 0.005) or tilted: decide by the side image; only re-place if it is really
  outside the rectangle (costs a move).
- `move_to` returned `reached` False / rejected: unreachable pose (y = ±0.4 at x 0.5 is reachable in the world).
- Wrong cell is irreversible (extra moves): the `assert` above checks src/dst before each move. Never skip it.

### Phase 7 — final check and park (≈ 60 steps)
```python
robot.open_gripper(); robot.go_home()      # or robot.move_joints(q0) if the start posture was not home
sc = cubes_in_cells(robot, cells, CUBE)
print(sc["occupancy"], [c for c in sc["occupancy"] if c] == TARGET, robot.state()["gripper_opening_m"], robot.state()["eef_pos"])
```
**Check**: occupancy `[None,'red','yellow','green','blue','purple']`, True, opening ≈ 0.08, eef ≈ (0.36, 0, 0.33).
Look at the side image yourself: the reading must be R,Y,G,B,P left to right.

## 3. Step budget (12000)

| phase | world steps | stop repairing after |
|---|---|---|
| 0 look | 0 | — |
| 1 calibrate (+home) | ≈ 500 | 2 retries (≈ 1500 total) |
| 2 measure | 0 | — |
| 3-6 moves | ≈ 250-310 each (≈ 1150) | 3 grasp retries per cube |
| 7 final | ≈ 60 | — |
| total | ≈ 1750 | keep ≥ 1000 steps for the final home and check |

## 4. What my world could not tell (check on the real robot)

- **Side camera pose**: my world's render ends up ~5 cm / 3° from `cameras.json` (that's what the calibration absorbed
  in testing). Real error may be larger; trust only the fitted pose with rms < 10 px.
- **Finger appearance**: real fingertips are green fin-ray all the way to the tips with yellow mounts; in my world the
  green parts are shorter and a black box (wrist camera) hides some. The detector uses green+yellow changed pixels and
  both fingers; check one calibration image by eye if rms is high.
- **Fingertip length / tool point** (±1-2 cm along z): grasp height is cube mid-height but at least 1.2 cm. If the
  first grasp shows the pads touching the table (arm stops short, `reached_down` False) or the cube is grasped only at
  its top edge (falls when lifted), pass `move_cube(..., grasp_z=...)` (e.g. 0.02 if the pads hit the table, 0.008 is the floor).
- **Cube size** (2.5 cm assumed from the 10.5 cm paper; could be 3 cm if paper is bigger): `pick.opening_m` after a
  grasp is the cube width — check it on the first move and change CUBE if it differs by > 4 mm.
- **Cube yaw from the wrist** was only approximate in my world (±20°); the fin-ray pads tolerate it, but look at the
  wrist image before the first grasp on a strongly rotated cube (purple, green).
- **Colours under real light**: the thresholds were set from the real t0 frame; re-check the occupancy printout.
- **Start posture**: assumed = home (the t0 wrist frame is consistent with home). Record q0 in phase 0.
