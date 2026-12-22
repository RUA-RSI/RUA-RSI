# Success contract — cups over blocks

## Goal condition
Task terms: cover the three blocks with the upside-down cups one at a time from left to right (dark blue — the block
nearest the left arm — then cyan, then green), cups always upside down; then uncover green, then dark blue, then
cyan; then both arms at their start pose.

Measured in the world (`success.py`):
- "covered": a cup's centre is within 2.5 cm (xy) of the block's centre and the cup rests on the table (z < 1.2 cm).
  Blocks must become covered in the order dark blue, cyan, green, and there must be a moment when all three are
  covered at once.
- "uncovered" (only counted after all three were covered): no cup centre within 7 cm of the block. They must become
  uncovered in the order green, dark blue, cyan, and at the end all three are uncovered.
- "home": both tool points within 3 cm of (0.255, 0, 0.157) and (0.255, -0.611, 0.157) with everything above true.
- "upside down": each cup's axis stays within ~37° of vertical (z-component of its axis > 0.8) at every step.

How the stage-2 agent sees it on the real robot:
- covered: in topdown the cube's colour is gone near its pixel (dark blue (229,206), cyan (306,202), green (383,205)
  in topdown_t0), with a yellow cup standing there (round, level top); `block_seen(...)` → wrist False, topdown False.
- uncovered: the cube is visible again (wrist True; topdown True when no arm is between it and the camera), the cup
  stands upside down elsewhere (back on its original spot).
- upside down: in every frame the cups show their closed, round top facing up; never a cup lying on its side.
- home: `robot.state()` tool points as above.

## When it must hold
The final state (all uncovered, arms home) at the end of the episode, reached through the orders above.
Fails for good: a cup tipped over / on its side (cannot be righted under the rules safely), uncovering a block out of
order (green must be first, cyan last), covering out of order (e.g. cup_right put on green before cyan is covered),
a block knocked over far / off the table, or running out of steps before the arms are home.

## What does not count
A script finishing without an error; `move_cup` returning ok; reaching a pose; covering only some of the blocks; a
cup "near" a block but with the block visible; uncovering in another order; ending with arms not home.
