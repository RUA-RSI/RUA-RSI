# Success contract: stack_tableware

**Goal (task terms):** exactly one bowl stack holding every bowl, and exactly one cup stack holding every cup, both on
the table. Colours, order, positions do not matter. Gripper open, arm back in the start posture.

**Measurable (world, success.py):** every `scene_bowl*` body upright (z-axis within ~25 deg of vertical), all within 3 cm
in xy of the lowest bowl, which stands on the table (z < 1 cm); same for every `scene_cup*`; bowl stack and cup stack
centres >= 10 cm apart (no cup in the bowls); everything over the table; gripper opening > 0.07 m; tool point within
3 cm of the home tool point (0.363, -0.008, 0.287).

**In the real cameras:** side image shows ONE bowl stack (concentric rims; count rim bands = number of bowls) and ONE cup
stack (count foot bands = number of cups), nothing else on the table, nothing lying on its side, the arm at the top
edge in its home posture, fingers open. Count the items before and after: the totals must match the start.

**When:** at the end of the episode, after `robot.open_gripper(); robot.go_home()`.
**Fails for good:** any bowl or cup off the table; a cup lying on its side that cannot be set upright.
**Does not count:** scripts finishing without error; `holding True`; reaching poses; a partial stack.
