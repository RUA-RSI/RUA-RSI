# Harness: cube_bowl on the real Franka (stage 2)

Read this first. Run each phase's script as one call, read what it prints, look at the side (and wrist)
image, then decide. Imports: `from library.skills.<module> import <fn>`. `observe()` / `locate_scene` cost 0
steps. If your runner does not keep Python variables between scripts, re-set what is noted (Q0, camera pose,
REF, PLACED) at the top of each script; `test_plan.py` is the whole plan in one file (dry-run in the world:
all 4 practice worlds succeeded, ~2200 steps).

## 1. Scene and goal

Side camera (960x540, `frames/side_t0.png`): the robot comes in from the top edge; **image right = +y (robot's
left), image down = +x (away from the robot)**. Wrist camera, hand pointing down: image up = +x, image right = -y,
the two fingers at the bottom.

| object | side px (u,v) | how to recognise | est. xyz (m), before calibration |
|---|---|---|---|
| red cube 1 | (510,211) | small, saturated red (RGB~130,23,21) | (0.42, 0.03) |
| red cube 2 | (526,278) | red | (0.49, 0.04) |
| dark-green cube 1 | (580,224) | small, very dark green (RGB~14,59,44, G>B) | (0.43, 0.10) |
| dark-green cube 2 | (440,281) | dark green | (0.50, -0.05) |
| yellow cube 1 | (502,350) | small, lemon yellow (RGB~166,145,55) | (0.57, 0.02) |
| yellow cube 2 | (603,336) | lemon yellow | (0.55, 0.11) |
| **orange-red bowl** (red cubes) | (203,196), left | big round, orange-red (RGB~127,55,37) | (0.41, -0.29) |
| **teal bowl** (dark-green cubes) | (773,135), top right | big round, blue-green (RGB~12,75,82, B>=G) | (0.34, 0.30) |
| **orange-yellow bowl** (yellow cubes) | (773,341), bottom right | big round, amber (RGB~151,104,55) | (0.57, 0.27) |
| distractors | black object (525,525), red strip at the bottom edge (635,539) | not cubes | x > 0.7: never go there |

Sizes are assumptions: cubes ~2.5 cm, bowls ~14 cm wide and ~7 cm tall. The relative layout is reliable; the
absolute positions are not (the side camera pose is a guess, maybe 5-10 cm off). **Do not act on them before
phase 1.** Colours: the red cubes are redder and darker than the orange-red bowl; the yellow cubes are lemon,
the bowl amber; the cubes are dark green, the bowl blue-green; the fingers are bright green with yellow mounts:
never take a finger for a cube.

**Success** (contract.md): all 6 cubes rest inside the bowl of their colour (not on the rim), bowls not moved or
tipped, distractors untouched, gripper open, arm back at the joints it had at the start.

## 2. Phases

### Phase 0: record the start (0 steps)
```python
st = robot.state(); print("Q0 =", st["joints"]); print(st["eef_pos"], st["pointing_down"], st["steps_left"])
```
Write Q0 down; the last phase returns there. (The t0 photo suggests the start posture may not be `go_home`.)

### Phase 1: calibrate the side camera (~250 steps)
```python
from library.skills.calibrate import calibrate_side_camera
GUESS_POS = [0.737, 0.0, 0.65]
GUESS_ROT = [[0.0, -0.939498, 0.342555], [1.0, 0.0, 0.0], [0.0, 0.342555, 0.939498]]
cal = calibrate_side_camera(robot, GUESS_POS, GUESS_ROT, tip_below_tcp=0.03)
print({k: cal.get(k) for k in ("ok", "rms_px", "max_px", "per_point_px", "used_points", "missed", "moved_from_guess_m", "steps")})
print("POS =", cal.get("pos")); print("ROT =", cal.get("rot"))
```
It visits 8 points (z 0.15-0.28, clear of the bowls), with the fingers closing across the image (yaw pi/2), finds the
finger pixels that changed in the side image, fits, and sets the pose if rms <= 15 px.
**Check:** `ok` True, `missed` empty. rms < 5 px: good. 5-15 px: usable (in the world it was ~12 px because the
world's hand hides the fingertips behind the wrist camera; expect 2-4 cm errors on the table: the wrist steps below
correct them, and phase 4 refits the camera from grasps). Look at the side image at one point: the fingers'
lowest visible ends should be where `robot.world_to_pixel("side", [x, y, z - 0.03])` says.
**If it fails:**
- `missed` / not seen: the gripper was out of the image or hidden by the arm (points far from the robot bring the
  arm close to the camera). Re-run with `points=[...]` (8 points, x 0.42-0.64, |y| <= 0.2, z 0.15-0.28).
- rms > 15 or `ok` False: some detections are wrong. Print `cal["pairs"]`, look at the images, drop or redo the bad
  ones, or click the fingertip pixels yourself and call `robot.fit_camera_pose("side", uv, xyz, guess={"pos": GUESS_POS, "rot": GUESS_ROT})`
  and `robot.set_camera_pose("side", pos, rot)`. As a last resort keep the guess (`robot.set_camera_pose("side",
  GUESS_POS, GUESS_ROT)`): the wrist corrections still work up to ~8 cm errors.
- If the real fingertips are clearly visible (not hidden), the detected point is the tip itself: then the right
  `tip_below_tcp` is about the distance from the tool point down to the finger end (0.0-0.03).

### Phase 2: measure everything (~30 steps)
```python
from library.skills.locate import locate_scene, cubes_to_move
robot.move_to([0.40, 0.0, 0.30])
scene = locate_scene(robot, cube_size=0.025, bowl_height=0.07)
```
**Check:** counts red 2, yellow 2, dark_green 2; 3 bowls with radius_m ~0.06-0.09; each cube's pixel matches the
table above (within ~20 px if nothing moved); `in_bowl` None for all; `area_ratio` 1.0-1.8.
**If** a count is low: a cube is hidden (by the hand: move it away, e.g. `robot.move_to([0.3, 0, 0.35])`) or the
colour test misses it under this light: read the pixel from the image yourself and use
`robot.pixel_to_plane("side", u, v, 0.0125)`; build the cube dict `{"colour", "xyz", "yaw": 0.0, "pixel"}` by hand.
A finger or shadow taken for a cube: ignore that entry. `area_ratio` ~2.5+ for all cubes: they are ~3-3.5 cm, pass
`cube_size=0.03` everywhere.

### Phases 3-8: one cube per call (~250-300 steps each; the first ~330)
```python
from library.skills.locate import locate_scene, cubes_to_move
from library.skills.transfer import transfer_cube
SLOTS = [(0.0, 0.022), (0.0, -0.022)]          # release offsets so 2 cubes in one bowl do not stack
scene = locate_scene(robot, cube_size=0.025, bowl_height=0.07, verbose=False)
todo = cubes_to_move(scene); c = todo[0]; print(c["colour"], c["pixel"], c["xyz"])
r = transfer_cube(robot, c, scene["bowls"], cube_size=0.025, release_z=0.11, hover_z=0.20,
                  wrist_ref_uv=REF, measure_ref=(REF is None), slot_offset=SLOTS[PLACED[c["colour"]] % 2])
print(r["picked"], r["in_target"], r["scene"]["counts"], r["scene"]["warnings"], r["wrist_ref_uv"])
```
Start with `REF = None; PLACED = {"red": 0, "yellow": 0, "dark_green": 0}`. After the first successful transfer
set `REF = r["wrist_ref_uv"]` (if not None). After each successful transfer `PLACED[colour] += 1`. Keep
`(r["cube_pixel"], r["grasp_xyz"])` of every successful pick for phase 4.

What `transfer_cube` does: hover 20 cm above the cube, re-centre with the wrist camera (prints `wrist: ... shift`),
go down, close (`holding`), lift; on the first cube it also opens once at hover height to measure where a centred
cube appears in the wrist image (REF, removes the hand-eye error) and grasps again; then above the bowl it
re-measures the bowl centre with the wrist camera (`wrist bowl centre ... correction`), releases at 11 cm (cube
~4 cm above the rim), lifts, parks at (0.40, 0, 0.30) and runs `locate_scene` again.

**Before each call** confirm in the side image that the cube at `c["pixel"]` really has colour `c["colour"]` (a
wrong bowl cannot be undone safely).
**Check after each:** `picked` True; `pick.opening_m` ~ cube size (0.02-0.03); the cube is gone from its spot and
is inside the right bowl in the side image (not on the rim: on the rim it sits higher, at the ellipse edge); the bowl
pixel moved < 8 px. `in_target` may under-count (a red cube in the orange-red bowl and two touching cubes are hard
for the colour mask) - trust the image.
**If it fails:**
- `holding` False, opening ~0: missed. Did the cube move (side image)? Run the phase again (re-located). Twice at
  the same place: look at the wrist image at hover (`robot.observe()["cameras"]["wrist"]["rgb"]`): is the cube
  between the fingers? If the fingers stopped above the cube or hit the table, change `grip_z` (default 0.0125;
  try 0.018 if the fingers touch the table, 0.010 if they close above the cube).
- `wrist shift ... too large, ignored` (> 8 cm): the camera calibration is far off: redo phase 1.
- `wrist ref rejected`: fine, the model hand-eye is used; try `measure_ref=True` on the next cube.
- opening_m > 0.035: two cubes or a rim grabbed: do not carry; `robot.open_gripper()`, re-locate.
- Cube dropped on the way: re-run the phase (it is re-located).
- Cube on the rim / outside the bowl: re-run the phase for it only if it sits flat on the table or clearly on the
  rim top; a cube leaning inside the bowl wall: leave it (a retry can tip the bowl).
- `wrist bowl centre` correction > 6 cm (ignored): the bowl blob was not found right; look at the image before
  releasing next time (`place_in_bowl(..., bowl_classes=None)` uses the side-camera centre).

### Phase 4 (after 4 successful picks, 0 steps): refit the side camera from the grasps
```python
from library.skills.calibrate import refit_from_grasps
print(refit_from_grasps(robot, PIXELS, GRASPS, POS, ROT, cube_size=0.025))   # POS/ROT from phase 1
```
The grasp positions are true cube positions, so this pose is better than the fingertip one (world: rms 0.5-0.9 px).
It is set only if rms <= 4 px. Then continue with phases 3-8.

### Phase 9: finish (~50-80 steps)
```python
from library.skills.place import finish
print(finish(robot, start_joints=Q0))
```
**Check:** `joints_err_rad` < 0.02, gripper 0 (open). Final side image: 2 red cubes in the left bowl, 2 dark-green
in the top-right teal bowl, 2 yellow in the bottom-right amber bowl, none on the table, bowls where they were.

## 3. Step budget
Phase 1 ~250, phase 2 ~30, transfers 6 x ~300 (first ~330), finish ~60: ~2200 of 12000 (world: 2205-2235).
Repairs: up to 3 tries per cube; after ~900 steps on one cube, do the others and come back. Recalibrating
(phase 1 again) costs ~250. At steps_left < 600 stop everything and run phase 9.

## 4. What the world could not tell (check on the real robot)
- **The side camera pose**: a guess from the frames (camera ~0.65 m above the table, ~20 deg from vertical, above
  the bottom edge of the image). Phase 1/4 must fix it. (In the world, even the renderer differed from the
  projection model by ~37 px in v for my guess, so calibration on the robot is the only truth.)
- **What the fingers look like from the side camera**: the world's hand hides the finger ends behind the wrist
  camera; the real fingers (bright green fin-ray pads, yellow mounts) may be fully visible. Check the first
  calibration image yourself.
- **Hand-eye of the wrist camera** (1-2 cm, several deg off on the real robot): REF (measured on the first grasp)
  removes it for the cubes; the bowl correction still carries it (bowls are big enough).
- **Cube and bowl sizes / heights, the tool-point length** (+-1-2 cm): watch the first descent and close.
- **How a cube lands in a bowl** after a ~4 cm drop (bounce, ends at the wall): look after each transfer.
- **Colours under the real light and the arm's shadow**: thresholds were set on the real t0 frame
  (`vision.class_masks`); if a class is missed, read the pixel yourself.
