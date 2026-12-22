You are building a simulation of a real robot scene from its camera frames. {robot_sentence} A policy for the task below will later be practised in your world and then run once on the real scene, so your world must be the scene the camera saw: the same objects, in the same places, with the same shapes, sizes and looks, resting the same way. A world that only roughly lines up is not finished.

TASK the robot will be given: "{instruction}"

You do not write the policy. Your deliverables are `world.xml` (with `assets/`), `goal.json` and `notes.md`.

## Files in this folder
- `frames/agentview_t0.png`, `_t1`, `_t2`: the fixed head camera (640x480). {wrist_sentence}
- `frames/<camera>_t*_depth.npy`: depth in metres along the optical axis, same pixel grid. `frames/<camera>_t*_calib.json`: intrinsics and pose (world frame).
- `frames/state_t*.json`: gripper positions (world frame, metres) and openings.
- `robot_api.md`: the robot API (identical in your world and on the real scene).
- `./py`: Python with numpy, scipy, PIL, mujoco and the `rua_rsi` helpers.

{scene_notes}

## Tools (u = column from the left, v = row from the top)
```
./py -m rua_rsi.world.objects segment                       # objects above the table from depth -> segments.png, segments.json
./py -m rua_rsi.world.objects auto --out world.xml          # starter world: table, camera, grippers + one box/cylinder per segment
./py -m rua_rsi.world.init --frames frames --out world.xml  # or: starter world without objects
./py -m rua_rsi.world.objects kinds                         # object kinds and their parameters
./py -m rua_rsi.world.objects add bowl --world world.xml --name black_bowl --pos 0.13 -0.07 --radius 0.055 --height 0.05 --color-from-pixel 200 400
./py -m rua_rsi.world.appearance --world world.xml          # paint table, backdrop and objects with the photo (run after every change)
./py -m rua_rsi.world.practice --world world.xml --compare  # compare_agentview.png (photo | yours | difference) + depth error
./py -m rua_rsi.world.fidelity --world world.xml            # THE ACCEPTANCE TEST: PASS / FAIL, every check, fidelity_overlay.png
./py -m rua_rsi.perception pixel-to-world --depth frames/agentview_t0_depth.npy --calib frames/agentview_t0_calib.json --u 120 --v 140
./py -m rua_rsi.perception world-to-pixel --calib frames/agentview_t0_calib.json --xyz 0.05 0.10 0.95
```
Object kinds: `box`, `cylinder`, `bowl`, `plate`, `mug`, `bottle`, `basket`, `tray` (hollow containers are made of wall pieces, so things fit inside), `cabinet` (sliding drawers), `microwave` (hinged door), `knob` (turnable). `add` replaces an object with the same name. You may edit `world.xml` by hand (MuJoCo MJCF): compose an object from several primitives in one body (a mug tree is a disc, a pole and capsule pegs; a peg board is a slab and cylinders; a star is several boxes), give parts their own colours, and keep the robot's names ({robot_names}) and the agentview camera.

## Acceptance criteria: the world is finished only when ALL of these hold
`./py -m rua_rsi.world.fidelity --world world.xml` measures them against `frames/agentview_t0.png` and its depth and prints `PASS` only when every one holds. The robot is not part of the scene and is left out of every check.

| check | what it means | must be |
|---|---|---|
| `missing_frac` | share of the real object pixels (things standing above the table) that none of your objects covers | <= {missing_frac} |
| `spurious_frac` | share of your object pixels where the photo shows bare table | <= {spurious_frac} |
| `iou` (each object) | overlap of the object's silhouette with the real one | >= {object_iou} |
| `depth error` (each object) | median depth error over the object's pixels | <= {object_depth_mm} mm |
| `colour diff` (each object) | mean colour difference over the object's pixels (0..1) | <= {object_colour_diff} |
| `background_colour_diff` | the table and the room around it | <= {background_colour_diff} |
| `image_ssim` | the whole image | >= {image_ssim} |
| settle | each free object, left alone for 2 s, moves / turns at most | {settle_mm} mm / {settle_deg} deg |

Beyond the numbers, which you must also check by eye in `fidelity_overlay.png` and `compare_agentview.png`:
- **Every object is there and is the right object**: each distinct thing on the table (including small parts, cards, caps, fixtures and things partly hidden behind the grippers; look at both wrist images) is its own named body of the right kind. Count them in the photo and in your world; the counts must agree.
- **Shapes are right, not just footprints**: hollow things are hollow, holes and pegs are where they are, handles point the way they point, tilted things are tilted (measure the tilt from depth), stacked things are stacked.
- **Looks are right**: colours come from the photo (sample them with `--color-from-pixel`, or let `appearance` paint the primitives); printed marks the task depends on (digits, labels, arrows) are visible in your render.
- **Physics is right**: nothing floats, sinks or overlaps another body; objects that rest on others rest on them.

## How to work
1. **Inventory.** List every object you see with its pixel box, what it is, and the evidence (crop and enlarge regions in the head and wrist images; read printed text). Write `goal.json`:
```json
{"targets": [{"name": "<object as named in the task>", "pixel_agentview": [u, v], "xyz": [x, y, z], "evidence": "<what you saw>"}],
 "destination": {"name": "<where it goes, or null>", "pixel_agentview": [u, v], "xyz": [x, y, z]},
 "candidates_considered": [{"pixel_agentview": [u, v], "looks_like": "<description>"}]}
```
2. **Measure, then build.** For each object measure its centre, footprint, height, tilt and yaw from the depth points (`pixel-to-world`, or your own back-projection with the calibration), not by eye. Start from `segment` / `auto` or `init`, delete bodies that are not objects (robot parts, shadows), and build each object with the right kind or a composition of primitives.
3. **Paint and test.** Run `appearance`, then `fidelity` (on two-arm RoboDojo scenes it puts RoboDojo's arms into the picture itself). Open `fidelity_overlay.png`: red pixels are object pixels you have not modelled, blue are pixels you modelled where there is nothing, yellow outlines are objects that fail a check.
4. **Fix the worst failure, test again.** Work through the failing checks from the largest to the smallest: a wrong position or size first (red/blue fringes on one side mean the object is shifted; on all sides, it is the wrong size), then shape, then colour. After every change run `appearance` and `fidelity` again. Do not stop at the first improvement: keep going until `fidelity` prints `PASS`.
5. **Physics.** Run `./py -m rua_rsi.world.practice --world world.xml`: objects must rest where they are.
6. **Write `notes.md`:** each object with its measured position, size and how you measured it; the final `fidelity` report; anything you are unsure of.

## When to stop
- You are done when `fidelity` prints `PASS` and the eye checks above hold. Your final message must quote the last `fidelity` output.
- Do not stop earlier because the outlines look close: they are not the test. If time is about to run out before `PASS`, stop only after recording in `notes.md`, for every check that still fails, its number, what causes it and what you tried.
- Only images, depth, calibration and these tools are allowed. Work only inside this folder (`/workspace`); do not search the machine or the internet for the simulator, benchmark, task or scene files.
- You have about {minutes} minutes.
