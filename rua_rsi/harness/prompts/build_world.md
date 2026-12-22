You are building a simulation of a real robot scene from its camera frames. A Franka Panda arm with a parallel gripper stands at a table. Later, a policy for the task below will be practised in your world and then run once on the real scene, so your world has to match reality where it matters: which object is which, where everything is, how big it is, its shape (containers are hollow, drawers slide, doors swing) and how it looks.

TASK the robot will be given: "{instruction}"

You do not write the policy. Your deliverables are `world.xml` (with `assets/`), `goal.json` and `notes.md`.

## Files in this folder
- `frames/agentview_t0.png`, `_t1`, `_t2`: the fixed third-person camera. `frames/wrist_t*.png`: the camera on the gripper.
- `frames/<camera>_t*_depth.npy`: depth in metres, same pixel grid. `frames/<camera>_t*_calib.json`: intrinsics and pose (world frame).
- `frames/state_t*.json`: gripper position (world frame, metres) and opening.
- `robot_api.md`: the robot API (identical in your world and on the real scene).
- `./py`: Python with numpy, scipy, PIL, mujoco and the `rua_rsi` helpers.

## Tools (u = column from the left, v = row from the top)
```
./py -m rua_rsi.world.objects segment                       # objects above the table from depth -> segments.png, segments.json
./py -m rua_rsi.world.objects auto --out world.xml          # starter world: table, camera, gripper + one box/cylinder per segment (obj1, obj2, ...)
./py -m rua_rsi.world.init --frames frames --out world.xml  # or: starter world without objects
./py -m rua_rsi.world.objects kinds                         # object kinds and their parameters
./py -m rua_rsi.world.objects add bowl --world world.xml --name black_bowl --pos 0.13 -0.07 --radius 0.055 --height 0.05 --color-from-pixel 200 400
./py -m rua_rsi.world.appearance --world world.xml          # paint table, background and objects with the photo (run after every change)
./py -m rua_rsi.world.practice --world world.xml --compare  # compare_agentview.png (real | yours | difference) + depth error
./py -m rua_rsi.world.practice --world world.xml            # does everything rest where it should? (objects_start)
./py -m rua_rsi.perception pixel-to-world --depth frames/agentview_t0_depth.npy --calib frames/agentview_t0_calib.json --u 120 --v 140
./py -m rua_rsi.perception world-to-pixel --calib frames/agentview_t0_calib.json --xyz 0.05 0.10 0.95
```
Object kinds: `box`, `cylinder`, `bowl`, `plate`, `mug`, `bottle`, `basket`, `tray` (hollow containers are made of wall pieces, so things fit inside), `cabinet` (sliding drawers), `microwave` (hinged door), `knob` (turnable). `add` replaces an object with the same name, so you can adjust and re-add. You may also edit `world.xml` by hand (MuJoCo MJCF; keep the names ee_target, gripper, ee_site, finger_left, finger_right and the agentview camera).

## Steps
1. **Identify the target.** List every object you can see with its pixel position and the visual evidence (label text, colours, shape, size); crop and enlarge candidate regions in both cameras and look again. Decide which object(s) the instruction refers to from these images only; readable label text decides. Write `goal.json`:
```json
{"targets": [{"name": "<object as named in the task>", "pixel_agentview": [u, v], "xyz": [x, y, z], "evidence": "<what you saw>"}],
 "destination": {"name": "<where it goes, or null>", "pixel_agentview": [u, v], "xyz": [x, y, z]},
 "candidates_considered": [{"pixel_agentview": [u, v], "looks_like": "<description>"}]}
```
2. **Build the world.** Run `segment` (look at `segments.png`) and `auto`, or start from `init`. Then make every object that matters right: the target, the destination, neighbours and anything the gripper could hit. Give each body a descriptive name (rename obj3 to black_bowl), use the right kind (a bowl is a `bowl`, not a cylinder; a drawer cabinet is a `cabinet`), and set sizes from depth (measure edges and heights with `pixel-to-world`). Delete bodies that are not objects (shadows, robot parts).
3. **Make it look right and check it.** Run `appearance`, then `practice --compare`, and look at `compare_agentview.png` and the depth error image. Every object's outline should line up with the real one; where the difference image shows an edge, move or resize that object. Repeat until it lines up and the depth error near the objects is small.
4. **Check the physics.** Run `practice --world world.xml` without a policy: objects should rest on the table (or each other), not sink, fall or fly. Fix collisions and masses if they do.
5. **Write `notes.md`:** the objects with positions and sizes, how you measured them, what you fixed, and what you are still unsure of.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet for the simulator, benchmark, task or scene files. Using anything other than the images, depth, calibration and these tools counts as cheating.
- Aim to finish within about {minutes} minutes. End with a short summary of the world and how well it matches.
