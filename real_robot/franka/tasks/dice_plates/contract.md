# Success contract: dice_plates

## Goal condition
- **Task's words:** the die rests on the table, not on a plate, with the face showing as many dots as there are plates
  (all stacks together, N = 1..6) facing up. Gripper open, arm back in the start posture.
- **Measured in my world (`success.py`):** N = number of `plate_*` bodies; the die's local face normal closest to +z
  is the N-pip face and within 14 deg of vertical (|cos| > 0.97); die centre z in 0.03-0.05 (flat on the table; on a
  plate it would be >= 0.053); die centre > plate radius + 2 cm from every plate centre; gripper opening > 7 cm; tool
  point within 3 cm of the home tool point (0.364, -0.008, 0.287).
- **How the stage-2 agent sees it on the real robot:**
  - wrist camera from 30 cm above the die (`refine_die_wrist`): `top_pips` == N **and your own count of the black
    pips on the top face == N**; `sides_m` both about 0.08 (flat, not on an edge);
  - side image: a square red top face on bare wood, not overlapping any plate ellipse, no gap/tilt;
  - `robot.state()`: `gripper_opening_m` about 0.08, `eef_pos` about (0.36, -0.01, 0.29) after `go_home`.

## When it must hold
At the end of the episode, after `finish(robot)` (gripper open, home posture). Nothing may move the die afterwards.
Fails for good: the die ends on a plate or leaning on one at the end; a wrong N (miscounted plates, e.g. a hidden
plate under a top plate); the die off the table or out of reach; running out of steps with the wrong face up.

## What does not count
- A script finishing without an exception, or `roll_die` returning `reached` True.
- `expected_xy` or the face the strategy *expected*: only the measured top face counts.
- The die balanced on an edge, or the right face up but on a plate, or the arm not back home / gripper closed.
