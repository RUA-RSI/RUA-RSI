# Success contract: cube_bowl

**Goal (task's terms).** Every cube rests inside the bowl of its colour: both red cubes in the orange-red bowl
(left), both dark-green cubes in the teal bowl (top right in the side image), both yellow cubes in the orange-yellow
(amber) bowl (bottom right). Not on the rim, not outside. Bowls not moved or knocked over; distractors (black object
and red strip at the bottom edge of the side image) untouched. Gripper open; arm back at its start posture.

**Measurable version (success.py, world).** For each cube: horizontal distance from its bowl's centre < 6.4 cm (inner
radius at the rim 7.2 cm minus 8 mm) and cube centre z < 6.5 cm (below the rim at 7 cm: not on the rim, not held).
Each bowl moved < 2 cm and tilted < 10 deg; distractor moved < 1 cm; gripper opening > 7 cm; every arm joint within
0.05 rad of its value at the start.

**How to see it on the real robot.** Final side image with the arm at its start posture: no red, dark-green or
yellow cube on the bare table; each cube colour appears only inside the ellipse of its bowl (inside the bowl interior,
not on the rim line, which is the bowl's outer outline); the three bowls' pixels within ~8 px of where they were at
t0 (left (203,196), top right (773,135), bottom right (773,341)) and their outlines still round/upright; the black
object at (528,525) unchanged. `robot.state()`: `gripper` 0 / `gripper_opening_m` ~0.08, joints = Q0 (recorded in
phase 0) within 0.02 rad. Red cubes inside the orange-red bowl are hard for the colour mask (the shaded bowl interior
is reddish): count them by eye in the side image, or from the wrist camera hovering 25 cm above the bowl.

**When it must hold.** At the end of the episode, with the gripper open and the arm at the start posture.
Fails for good: a bowl knocked over or pushed so cubes spill; a cube dropped into the wrong bowl and not recoverable
(re-picking from inside a bowl is possible but risks tipping it); running out of steps with a cube held.

**What does not count.** A script finishing without an error; `reached` True; `holding_something` True; a cube
"placed" according to the skill's return value but seen on the rim/outside; 5 of 6 cubes.
