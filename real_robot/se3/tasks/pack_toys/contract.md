# Success contract

## Goal condition (task's terms)
All four objects — toy car, hammer, red shoe, toothbrush — are inside the open cardboard box, each **lying** with
its **front end pointing left** (+y, toward the left arm); the box is where it was and not turned; both grippers
have let go and both arms are back at their start (home) pose.

Front ends: car = nose / windshield end; hammer = steel head; shoe = toe; toothbrush = bristle head.

## Measurable version (success.py, checked every step in my world)
- each object's centre is inside the box footprint (box frame, 5 mm margin) and below z = 0.12 (on the floor or on
  another object in the box, not resting on a wall);
- each object's front axis (projected to the table) is within 35 deg of world +y;
- box centre moved < 3 cm and box yaw changed < 10 deg since the start;
- both tool points within 5 cm of home.

## How the stage-2 agent sees it in the real cameras
- topdown: no orange/red/light-blue/black-handle pixels outside the box outline; inside the box the car nose,
  hammer head, shoe toe and toothbrush head are at the LEFT end (smaller u) of each object;
- wrist cameras at a view pose over the box (`view_point(robot, 'left', [0.45,-0.25], z=0.30)`): same check,
  closer; nothing hanging over a wall;
- box: its near-left top corner still at about topdown (225,237) and near wall still slanted the same way;
- `robot.state()`: both `gripper_opening` > 0.08 (open), tool points ~ (0.256, 0.003, 0.152) / (0.256, -0.61, 0.148).

## When it must hold
At the end of the episode, after the final `go_home`. Nothing may be pending (an object still in a gripper).

## Fails for good
- the box pushed or turned (arms or a carried object hitting it — carry above its walls/flaps, see harness);
- an object knocked off the table / out of reach;
- running out of the 4800 steps before the last object and go_home.

## What does not count
A script finishing without an error; a move `reached: True`; `held: True`; three of four objects; an object
inside the box with its front pointing right/forward/back; an object resting on the box wall.
