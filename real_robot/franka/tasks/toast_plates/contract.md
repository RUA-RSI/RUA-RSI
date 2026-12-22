# Success contract: toast_plates

## Goal condition (task's terms)
Each of the two plates (orange, dark blue) holds exactly one slice of bread, resting on the plate (not on the rim, not on
the table). Either slice may go on either plate. The toaster is not moved or knocked over. At the end the gripper is open
and the arm is back at its start (home) posture.

## Measurable version (success.py, in the world)
- each slice's centre is within 4.5 cm (horizontally) of exactly one plate centre and its centre height is < 3 cm
  (lying flat, not standing or leaning on the rim / toaster); the two slices are on different plates;
- the toaster's base moved < 1 cm and is not tipped (|quat w| >= 0.99);
- gripper opening >= 7 cm; all 7 joints within 0.05 rad of home [0, -0.628, 0, -2.513, 0, 1.885, 0.785].

## How the stage-2 agent sees it on the real robot
- Side camera, arm at home: inside the orange disc there is one tan/orange-crust rectangle (~9x9 cm, about 60x60 px at
  v~330), and inside the dark blue disc another one. Both rectangles are fully inside their disc outlines (plate colour
  visible all around, or at least the rectangle does not cross the plate's outer edge by more than ~1 cm / 8 px). No tan
  rectangle on the bare table. The toaster opening is empty (no crust band above it at v 60-130).
- The toaster is at the same pixels as in the first frame of the episode (front bottom edge v~210, u 430-590), upright.
- `robot.state()`: `gripper_opening_m` ~0.08, joints ~home.

## When it must hold
At the end of the episode (after `finish(robot)`), with the gripper open and the arm at home.
Fails for good: two slices on one plate (a flat slice is 9 cm wide, wider than the 8 cm gripper: it cannot be picked up
again, only pushed); the toaster knocked over; a slice dropped on the floor.

## What does not count
A script finishing without an error; `pick_slice` returning ok; reaching a pose; one slice on a plate; slices on the
plates but the arm not at home or the gripper closed.
