# Simulators and their tools

Four simulators are available. Each gives a different view of the same scene; use the one that tests what you change.

1. **MuJoCo world (physics, the agent's world of a scene).** `./py -m rua_rsi.world.practice --world W --policy test.py --goal G --frames F`
   runs a script with `run(robot)` (the real robot's API) in the world and reports milestones and where every object ended.
   - `--perturb-seed S`: objects shifted by 1–2 cm. `--move-during S`: the target (even S) or destination (odd S) is moved by
     3–6 cm when the gripper first comes within 12–20 cm of it.
   - `--physics-seed S`: other physics for the same world (friction ×0.6–1.4, object masses ×0.7–1.4): a skill that works
     only for one set of physical parameters will not work on the real robot.
   - The world's gripper has no arm: it reaches anywhere. Check reach separately (4).
2. **Live episodes in the worlds (the evaluation).** Every version you write is tried by live agents in the training worlds
   with randomization; their records are in `store/`.
3. **Blender (appearance: photorealistic light and shadows).** `./py -m rua_rsi.sim.render --world W --out DIR --tag T --light-seed S [--perturb-seed P]`
   renders the world's cameras with Blender (path tracing, a random sun, area light and ambient level per light seed) and
   writes them like real frames: `<camera>_<T>.png`, `_depth.npy`, `_calib.json`, plus `truth_<T>.json` (the true object
   positions). `--engine mujoco` writes MuJoCo's own render instead. Test perception on them without moving anything:
   ```python
   from rua_rsi.sim.frames_robot import FramesRobot
   from library.skills.perception import measure          # any skill that only observes
   r = FramesRobot("DIR", "T")                            # observe() returns the rendered frames
   print(measure(r, (x, y), 0.08))                        # compare with truth_T.json
   ```
   (`rua_rsi.sim.frames_robot` is for your tests only; skills themselves import only numpy, math and library.skills.)
4. **Reach (the real arm's kinematics).** `./py -m rua_rsi.sim.reach --frames F --xyz X Y Z [--xyz ...]`: whether a Panda
   can put its gripper, pointing down, at each point, and the margin.
