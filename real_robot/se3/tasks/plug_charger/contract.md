# Success contract

**Goal (task's terms):** the white charger is plugged into one socket of the power strip with its prongs fully
inserted, the robot has let go of it, and both arms are back at their start (home) pose.

**Measurable version (world, success.py):** the charger's prong tips are inside one socket opening of the strip
(within the hole in strip coordinates, below the strip top), the prongs point down (prong axis z < -0.95), the
charger body rests on the strip top (centre <= top + h/2 + 4 mm), and both tool points are within 3 cm of home;
all of this for 10 consecutive steps (so the charger stays in after release).

**How to see it on the real robot:** topdown: the white cube stands upright on the strip's top over one outlet,
no gap under it and no metal blades visible; it is not touched by any finger; the arms are folded at home
(state eef ~ (0.254,0.003,0.159) and (0.254,-0.610,0.155)). Before leaving, a wrist view from the side shows the
cube's bottom flush with the strip. `insert_search` reporting z_end within 4 mm of z_full supports it.

**When it must hold:** at the end of the episode (after go_home). Fail for good: knocking the charger or strip off
the table, damaging/forcing the strip off its place so outlets cannot be reached, running out of steps with an arm
holding the charger.

**What does not count:** a script finishing without error; reaching a pose; `inserted: True` alone; the charger
lying on the strip or resting on its prong tips; the charger still in the gripper; arms not home.
