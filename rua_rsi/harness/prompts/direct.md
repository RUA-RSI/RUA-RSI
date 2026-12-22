You are controlling a robot arm (a Franka Panda with a parallel gripper) at a table, through a small Python API.

TASK: "{instruction}"

You cannot touch the robot now. When you finish, the orchestrator runs your `policy.py` once on the real scene: one attempt, at most {max_steps} control steps (20 per second).

## Files in this folder
- `frames/agentview_t0.png`, `_t1`, `_t2`: the first frames from the fixed third-person camera. `frames/wrist_t*.png`: the camera on the gripper.
- `frames/<camera>_t*_depth.npy`: depth in metres on the same pixel grid. `frames/<camera>_t*_calib.json`: camera intrinsics and pose in the world frame.
- `frames/state_t*.json`: gripper position (world frame, metres) and opening.
- `robot_api.md`: the API your policy receives. Read it.
- `library/`: skills and notes from earlier tasks (read `library/README.md`; it may be empty).
- `./py`: Python with numpy and the `rua_rsi` helpers. Use it to run your own scripts.

Useful commands (u = column from the left, v = row from the top):
```
./py -m rua_rsi.perception pixel-to-world --depth frames/agentview_t0_depth.npy --calib frames/agentview_t0_calib.json --u 120 --v 140
./py -m rua_rsi.perception world-to-pixel --calib frames/agentview_t0_calib.json --xyz 0.05 0.10 0.95
```
You can also write a small script that loads the `.npy`/`.json` files with numpy.

## Identify the target first
Before planning any motion:
1. List every object you can see, with its pixel position in `agentview_t0.png` and the visual evidence: label text you can read, colours, shape, size. Zoom in: crop and upscale each candidate region (in both cameras) and look again.
2. Decide which object(s) the instruction refers to using only what these images show. Do not rely on what a product or brand usually looks like in real life, or on anything you remember about robot benchmarks; the objects here can look different. Readable label text decides. If you are unsure, say so and explain how you chose.
3. Write `goal.json`:
```json
{"targets": [{"name": "<object as named in the task>", "pixel_agentview": [u, v], "xyz": [x, y, z], "evidence": "<what you saw>"}],
 "destination": {"name": "<where it goes, or null>", "pixel_agentview": [u, v], "xyz": [x, y, z]},
 "candidates_considered": [{"pixel_agentview": [u, v], "looks_like": "<description>"}]}
```
`xyz` is the object's centre in the world frame (metres). Use `"destination": null` if the task has no destination.

## What to do
1. Estimate the 3-D positions and sizes of the objects that matter, in the world frame, from pixels and depth. Cross-check with both cameras when you can.
2. Write `policy.py` with `run(robot)` that completes the task (approach from above, grasp, lift, move, place, release). You may call `robot.observe()` inside `run` to re-locate things.
3. Write `notes.md`: the positions you estimated, your plan, and anything worth remembering for similar tasks later.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet for the simulator, benchmark, task or scene files. Using anything other than the images, depth, calibration and the robot API counts as cheating.
- `policy.py` may import only `numpy` and `math`.
- You cannot run `policy.py` on the robot.
- Aim to finish within about {minutes} minutes. End with a short summary of your plan.
