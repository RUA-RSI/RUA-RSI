# Harness: cube_bowl on the real Franka (stage 2)

Read this first. Run each phase's script as one call, read what it prints, look at the side (and wrist) image,
then decide. Imports: `from library.skills.<module> import <fn>`. `observe()` / `locate_scene` cost 0 steps.
If Python variables do not survive between your scripts, paste the printed values (Q0, POS/ROT, BOWLS, REF,
PLACED) at the top of the next script. `test_plan.py` is the whole plan in one file; in my world it succeeded on the
nominal world and perturb seeds 1, 2, 3 in ~2650 of 12000 steps.

## 1. Scene and goal

Side camera (960x540, `frames/side_t0.png`): the robot comes in from the top edge; **image right = +y (robot's
left), image down = +x (away from the robot)**. Wrist camera, hand pointing down: image up = +x, image right = -y,
fingers at the bottom.

| object | side px (u,v) at t0 | how to recognise | est. xyz (m), before calibration |
|---|---|---|---|
| red cube 1 | (510,211) | small, saturated deep red (RGB~135,27,25) | (0.42, 0.03) |
| red cube 2 | (526,277) | deep red | (0.49, 0.04) |
| dark-green cube 1 | (580,224) | small, very dark green (RGB~14,59,44, G>B) | (0.43, 0.10) |
| dark-green cube 2 | (438,281) | dark green | (0.50, -0.05) |
| yellow cube 1 | (502,349) | small, lemon yellow (RGB~166,145,57) | (0.57, 0.02) |
| yellow cube 2 | (604,334) | lemon yellow | (0.55, 0.11) |
| **orange-red bowl** (for red) | (203,196), left | big round bowl, orange-red (RGB~127,55,37) | (0.43, -0.27) |
| **teal bowl** (for dark-green) | (773,135), top right | big round bowl, blue-green (RGB~12,75,82, B>=G) | (0.355, 0.30) |
| **orange-yellow bowl** (for yellow) | (773,341), bottom right | big round bowl, amber (RGB~151,104,55) | (0.58, 0.26) |
| distractors | black object (528,525); red strip cut by the bottom edge (635,539) | not cubes | x > 0.7: never go there |

Sizes are assumptions: cubes ~2.5 cm (25 px wide at ~0.7 m), bowls ~15 cm across the rim, ~7 cm tall. The
relative layout is reliable; absolute positions depend on my camera guess (maybe 5-10 cm off): **do not act on
them before phases 1-3.** Colours: red cubes are darker/redder than the orange-red bowl (G/R < 0.27 vs 0.27-0.58);
yellow cubes lemon (G/R > 0.8), the bowl amber (0.58-0.79); cubes dark green (G/B 1.1-1.8), the bowl blue-green
(G/B < 1.08); the fingers are bright green (G/B > 1.8) with yellow mounts: never take a finger for a cube.
Counts: 2 of each colour. No order is required.

**Success** (contract.md): all 6 cubes rest inside the bowl of their colour (not on the rim), bowls not moved or
tipped, distractors untouched, gripper open, arm back at the joints it had at the start (Q0).

## 2. Phases

### Phase 0: record the start (0 steps)
```python
st = robot.state(); print("Q0 =", st["joints"]); print(st["eef_pos"], st["pointing_down"], st["steps_left"])
```
Write Q0 down; phase 10 returns there.

### Phase 1: calibrate the side camera from the fingertips (~250 steps)
```python
from library.skills.calibrate import calibrate_side_camera
GUESS_POS = [0.737, 0.0, 0.65]
GUESS_ROT = [[0.0, -0.939498, 0.342555], [1.0, 0.0, 0.0], [0.0, 0.342555, 0.939498]]
cal = calibrate_side_camera(robot, GUESS_POS, GUESS_ROT, tip_below_tcp=0.03)
print({k: cal.get(k) for k in ("ok", "rms_px", "max_px", "per_point_px", "used_points", "missed", "moved_from_guess_m", "steps")})
print("POS =", cal.get("pos")); print("ROT =", cal.get("rot"))
```
8 points (z 0.15-0.28, clear of the bowls), fingers across the image (yaw pi/2); the changed finger-coloured
pixels give the gripper; the fit is set if rms <= 15 px.
**Check:** `ok` True, `missed` has <= 1 point. rms < 5 px good; 5-15 px usable (world: 8-12 px, because the world's
wrist camera hides the finger ends; it can leave the pose 5-10 cm off: phase 3 corrects that). Look at the side
image at the last point: the gripper should be near `robot.world_to_pixel("side", eef_pos)` (within ~30 px).
**If it fails:**
- several `missed`: gripper out of view or hidden by the arm. Re-run with `points=[...]` (8 points, x 0.42-0.64,
  |y| <= 0.2, z 0.15-0.28).
- rms > 15 / `ok` False: print `cal["pairs"]`, look at the images, click the finger-end pixels yourself and call
  `robot.fit_camera_pose("side", uv, xyz, guess={"pos": GUESS_POS, "rot": GUESS_ROT})`, then
  `robot.set_camera_pose("side", fit["pos"], fit["rot"])`. Last resort: keep the guess
  (`robot.set_camera_pose("side", GUESS_POS, GUESS_ROT)`): phase 3 tolerates ~10 cm.
- On the real robot the finger ends may be fully visible (not hidden like in the world): then the detected point
  is the real tip, and `tip_below_tcp` ~0.0-0.02 fits better (try it if rms is > 8 px).

### Phase 2: locate everything (~30 steps)
```python
from library.skills.locate import locate_scene
robot.move_to([0.40, 0.0, 0.30])
scene = locate_scene(robot, cube_size=0.025, bowl_height=0.07)
```
**Check:** counts red 2, yellow 2, dark_green 2; 3 bowls with radius_m ~0.06-0.10; each cube's pixel within ~20 px
of the table above; `in_bowl` None for all; `area_ratio` 0.6-1.8.
**If** a count is low: a cube hidden by the hand (move away: `robot.move_to([0.3, 0, 0.35])`) or the colour test
misses it under this light: read the pixel yourself, `robot.pixel_to_plane("side", u, v, 0.0125)`, and add
`{"colour", "xyz", "yaw": 0.0, "pixel": [u, v], "in_bowl": None}` to `scene["cubes"]`. A finger/shadow taken for
a cube: delete that entry. A bowl missing: add `{"xyz": [x, y, 0], "pixel": [u, v], "radius_m": 0.075}` from its
bbox centre pixel projected at z = 0.035.

### Phase 3: survey with the wrist camera and refit the side camera (~450-500 steps)
```python
from library.skills.survey import survey_and_refit
sv = survey_and_refit(robot, scene, cube_size=0.025, bowl_height=0.07)
print({k: sv.get(k) for k in ("ok", "rms_px", "max_px", "moved_m", "used", "failed", "steps")})
BOWLS = sv["bowls"]; print("BOWLS =", BOWLS); print("POS =", sv.get("pos")); print("ROT =", sv.get("rot"))
robot.move_to([0.40, 0.0, 0.30])
scene = locate_scene(robot, cube_size=0.025, bowl_height=0.07)
for k, b in scene["bowls"].items(): BOWLS.setdefault(k, b)
```
Hovers 20 cm over each cube (26 cm over each bowl), moves over the wrist-camera centre until it stops moving, and
fits the side camera to (side pixel, measured position) of all 9. It never descends or closes: nothing can be moved.
**Check:** `ok` True, rms < 6 px (world: 3.1-3.5 px), `failed` empty; after the re-locate the cubes' xyz agree with
`sv["cubes"]` within ~1 cm; every bowl in BOWLS. Print-out lines `survey cube ... -> wrist (...)`: the shift
from side to wrist estimate shows how wrong the phase-1 pose was.
**If it fails:**
- a cube `not seen`: its side estimate is > ~10 cm off (or it is under the hand). Look at the wrist image
  (`robot.observe()["cameras"]["wrist"]["rgb"]`) at that hover point; if the cube is in view, the colour mask
  misses it. If several are not seen, phase 1 is badly wrong: redo phase 1 with clicked pixels.
- rms > 6: an outlier (wrong blob); look at `sv["pairs"]` and `per_point_px`, delete the bad entry from
  `scene["cubes"]`/`scene["bowls"]` and re-run (`use_bowls=False` uses cubes only). Not converging at all: keep the
  phase-1 pose; the per-grasp wrist centring still works.
- The real wrist hand-eye is 1-2 cm off: that becomes a constant 1-2 cm shift of the whole fitted scene. Harmless
  for picking (wrist centring at each grasp + REF) and for bowls (15 cm wide, release near the centre).

### Phases 4-9: one cube per call (~260-320 steps each; the first ~360)
```python
from library.skills.locate import locate_scene, cubes_to_move
from library.skills.transfer import transfer_cube
SLOTS = [(0.0, 0.022), (0.0, -0.022)]          # release offsets so 2 cubes in one bowl do not stack
scene = locate_scene(robot, cube_size=0.025, bowl_height=0.07, verbose=False)
todo = cubes_to_move(scene); c = todo[0]; print(c["colour"], c["pixel"], c["xyz"])
r = transfer_cube(robot, c, BOWLS, cube_size=0.025, release_z=0.11, hover_z=0.20,
                  wrist_ref_uv=REF, measure_ref=(REF is None), slot_offset=SLOTS[PLACED[c["colour"]] % 2])
print(r["picked"], r["pick"].get("reason"), r["pick"]["opening_m"], r["place"] and r["place"]["wrist_converged"],
      r["in_target"], r["scene"]["counts"], r["scene"]["warnings"], r["wrist_ref_uv"])
```
Start with `REF = None; PLACED = {"red": 0, "yellow": 0, "dark_green": 0}`. After the first successful transfer
set `REF = r["wrist_ref_uv"]` (if not None); after each successful transfer `PLACED[colour] += 1`.

What `transfer_cube` does: hover 20 cm above the cube, re-centre with the wrist camera (prints `wrist: ... shift`);
**if the wrist camera does not see the cube it does not descend** (`reason` "not_seen_by_wrist"); go down to
1.25 cm, close (`holding`), lift; on the first cube it also opens at hover once to measure where a centred cube
appears in the wrist image (REF) and grasps again; above the bowl it re-centres on the bowl with the wrist camera
until two looks agree (`wrist_converged`), releases at 11 cm (cube ~2.5 cm above the rim), lifts, parks at
(0.40, 0, 0.30) and runs `locate_scene` again.

**Before each call** confirm in the side image that the cube at `c["pixel"]` really has colour `c["colour"]`
(a cube in the wrong bowl cannot be undone safely). `cubes_to_move` skips cubes already in their bowl.
**Check after each:** `picked` True; `opening_m` 0.02-0.03 while holding; the cube is gone from its spot and lies
inside the right bowl in the side image (inside the ellipse, not on its outline); bowls unmoved (< 8 px).
`in_target` / counts under-count red cubes inside the orange-red bowl (the bowl's shaded interior is red to the
mask): trust the image (in the world red count drops to 1 after both red cubes are in: normal).
**If it fails:**
- `reason` "missed" (opening ~0): did the cube move (side image)? Run the phase again (it re-locates). Twice at the
  same place: look at the wrist image at hover; fingers stop above the cube -> `grip_z=0.010`; fingers touch the
  table -> `grip_z=0.018` (the real tool point may be 1-2 cm off).
- `reason` "not_seen_by_wrist": the side estimate is wrong for that cube, or it is not a cube (a fallen cube on a
  bowl rim, a shadow). Look at the side image. Do not repeat more than twice; move on to other cubes.
- opening_m > 0.035: two cubes or a rim grabbed: `robot.open_gripper()` where it is (hover height), re-locate.
- `wrist_converged` False: the release used the unconfirmed centre: check the side image now.
- Cube dropped on the way / outside a bowl on the table: re-run the phase (it is re-located and re-picked).
- Cube on the rim or leaning on the inside wall: if it is clearly on the rim top, re-pick it only if the wrist
  view shows it between the fingers with the bowl wall not under the fingers; a cube leaning inside the wall
  counts as inside: leave it (a retry can tip the bowl).
- A cube in the wrong bowl: only re-pick it if it lies flat in the bowl centre; otherwise leave it and finish the
  rest (a tipped bowl loses all its cubes).

### Phase 10: finish (~50 steps)
```python
from library.skills.place import finish
print(finish(robot, start_joints=Q0))
```
**Check:** `joints_err_rad` < 0.02, gripper 0 (open). Final side image: 2 red cubes in the left bowl, 2 dark-green in
the top-right teal bowl, 2 yellow in the bottom-right amber bowl, none on the table, bowls where they were.

## 3. Step budget
Phase 1 ~250, phase 2 ~30, phase 3 ~470, transfers 6 x ~280 (first ~360), finish ~50: ~2650 of 12000 (world:
2628-2654). Repairs: up to 3 tries per cube; after ~900 steps on one cube do the others and come back. Redoing
phase 1+3 costs ~720. At steps_left < 600 stop repairing and run phase 10 (with nothing held).

## 4. What the world could not tell (check on the real robot)
- **The side camera pose**: a guess from one photo (camera ~0.65 m up, ~20 deg from vertical, above the bottom
  image edge). Phases 1 and 3 must fix it; check phase 3's rms.
- **How the fingers look from the side camera**: the world's wrist camera hides the finger ends; the real ones may
  be visible (see phase 1, `tip_below_tcp`).
- **Wrist hand-eye** (1-2 cm, some deg): REF (first grasp) removes it for cubes; bowls absorb it.
- **Cube and bowl sizes / heights and the tool-point length** (+-1-2 cm): watch the first descent and close
  (`opening_m` ~ cube size).
- **How a cube lands in a real bowl** after a ~2-4 cm drop (bounce, roll to the wall): look after each transfer.
  The world's bowls are straight-walled segment bowls; the real ones are smooth and rounder.
- **Colours under the real light and the arm's shadow**: thresholds were set on the real t0 frame
  (`vision.class_masks`); if a class is missed, read the pixel yourself.
