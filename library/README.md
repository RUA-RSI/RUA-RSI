# Library (harness v1)

What earlier tasks verified in their own worlds, passed from task to task in an evolve chain. It starts empty.

- `nodes/<phase>.md`: repair notes indexed by the phase they belong to (`locate`, `world_building`, `approach`, `grasp`,
  `lift`, `transport`, `place`, `release`, `articulate`, ...). One note per problem: **symptom** (milestone, video,
  numbers) -> **cause** -> **repair** -> **evidence** (practice runs before / after).
- `skills/`: reusable, verified Python functions that `policy.py` may import (`from library.skills.grasp import ...`);
  they may import only `numpy` and `math`.
- `CHANGELOG.md`: one entry per task.
- `negative.md`: tasks whose final policy did not pass in their own world; their proposed edits were not kept.

Treat everything here as advice from earlier scenes: check it against the current images.
