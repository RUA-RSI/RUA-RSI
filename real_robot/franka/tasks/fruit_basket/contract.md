# Success contract: fruit_basket

## Goal condition (task's terms)
All three fruits (banana, orange/tangerine, mango) rest inside the LEFT basket (the colander, base y < 0). All three
vegetables (corn, eggplant, napa cabbage) rest inside the RIGHT basket (solid bowl, base y > 0): none on the table,
none in the colander. Neither basket moved or tipped over. Gripper open, arm back in the start posture.

## Measurable version (world, success.py)
- each fruit body's xy within 0.14 m of the colander centre (0.581, -0.183) and z < 0.12;
- each vegetable body's xy within 0.14 m of the bowl centre (0.589, 0.210) and z < 0.12;
- each basket's xy within 2 cm of its start, its z axis within ~14 deg of vertical;
- gripper opening > 7 cm; tool point within 3 cm of the home tool point (0.36, 0.0, 0.29).

## How the stage-2 agent sees it on the real robot
With the arm at home (`park(robot)`), in the SIDE image: the colander (left, perforated) contains the yellow
curved banana, the round uniform orange and the red->yellow mango; the solid right bowl contains the pale
kernel-textured corn, the dark purple eggplant and the mint-green cabbage; nothing coloured lies on the beige table
outside the two blue outlines; both baskets sit where they were at the start (compare their rims with the first live
side image). `basket_report(robot, BOWL, COLANDER)` gives the same as a hint (lists `colander`, `bowl`, `table`), but
your own look at the image decides. `robot.state()`: `gripper` 0 (open), `eef_pos` ≈ (0.36, 0.0, 0.29).

## When it must hold
At the END of the episode, after the last command (`park(robot)` = gripper open + `go_home()`).
Fails for good: a basket tipped over or dragged off its place (cannot be fixed with the gripper safely); running out
of steps with a vegetable on the table or in the colander.

## What does not count
A script finishing without an error; `transfer_object` returning `ok` (it only means the gripper still held
something at release, not that the fruit landed in the colander); reaching a pose; two of three fruits; fruits in the
colander but a vegetable left on the table or dragged along into the colander.
