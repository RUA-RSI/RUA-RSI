# Success contract: cup pairs

## Goal condition
**Task's terms:** two blocks of the same colour are uncovered at the same time; one cup lifted at a time; never two
different-coloured blocks left uncovered together (after a mismatching lift, one of the two is covered again before
anything else); cups and blocks stay on the table; gripper open, arm back in the start posture. Fewer lifts is better.

**Measured in my world (`success.py`):** at the end, exactly two blocks have no cup resting within 4 cm (xy) of them and
their colours (body name suffix) are equal; no block moved > 3 cm or left the table; every cup is upright and resting on
the table; gripper opening > 7 cm; tool point within 6 cm of the start posture (0.363, 0.005, 0.287). Failure latches if
3+ blocks were ever uncovered at once, or two different-coloured blocks stayed uncovered with every cup resting for more
than 300 steps (the time allowed to cover one again). Lifts are counted (a cup leaving the table from over a block).

**In the real cameras:** side image: exactly two coloured blocks visible on the table at two of the five cup spots, the
same colour (compare them side by side in the same image), their two cups standing upright ~13 cm towards the robot
(higher in the image); the other three cups standing over their spots with no block colour showing at their rims.
`robot.state()`: `gripper_opening_m` ~0.08, `eef_pos` ~(0.36, 0.0, 0.29), `steps_left` > 0.

## When it must hold
At the end of the episode, after `robot.go_home()`. The game ends as soon as a pair is uncovered: do not lift anything
after that. Fails for good: two different-coloured blocks left uncovered (not immediately re-covered); a cup knocked
over or a block pushed off its spot / out of view; a block carried away inside a cup.

## What does not count
A script finishing without an error; the arm reaching its poses; `holding_something` True; a pair found but the arm not
at home or the gripper closed; a single uncovered block; a pair whose colours you did not compare by eye.
