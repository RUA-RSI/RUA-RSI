# Success contract: cube_order

**Goal (task terms).** In the side camera, left to right: red, yellow, green, blue, purple; each cube upright and
inside its own marked cell (one per cell, one cell empty), reached in the minimum number of moves (here **4**), then the
gripper open and the arm back in its start posture.

**Measurable (my world, `success.py`).** Every cube's centre lies inside exactly one cell rectangle (|dx| < 6.8 cm,
|dy| < 5.25 cm of the cell body), z < 2 cm, tilt < 10°; the five cells used are distinct and in increasing base y
(= left to right in the side image) in the order R,Y,G,B,P; exactly 4 cube lifts happened in the episode; gripper
opening > 7 cm; tool point within 3 cm of where it started.

**How stage 2 sees it on the real robot.** With the arm at its start posture, `cubes_in_cells(...)["occupancy"]` =
`[None,'red','yellow','green','blue','purple']`, `outside` = [], every `edge_m` > 0; and by eye in the side image:
reading left to right red, yellow, green, blue, purple, every cube standing on white paper, none overhanging the paper
edge. `robot.state()`: `gripper_opening_m` ≈ 0.08, `joints` ≈ q0 recorded in phase 0.

**When.** At the end of the episode. Fails for good: a 5th pick (any extra move — including re-picking a cube "to fix"
it when it is already inside its cell, or a pick of the wrong cube), a cube put down outside a cell or on another cube,
a cube left tilted / on a cell edge that has to be re-placed (that costs a move, but is still better than leaving it
outside). A missed grasp where the cube never left its cell is not a move.

**Does not count.** A script finishing without error; `move_cube` returning ok; reaching home; 3 of 4 moves done;
the occupancy printout alone if the side image disagrees.
