# v3 (parent v2: 31/36)

v2's 5 failures: 2 bowl-on-plate placements at a stale plate position, 1 can dropped on the can
already in the basket (measure returned the can, not the basket), 1 upright bottle released on a
sloped rack, 1 target off the table from t0 (environment fault, not fixable).

## library/skills/perception.py
- `measure` at a flat object merged with a taller neighbour now returns the flat object (the taller
  neighbour's disc is removed and the rest re-measured; printout `[low part ...]`). New `exclude=`
  option on `points`/`scan`/`measure`.
  Need: store/v2/eval/spatial_t22_i3_s1 (both plate measures returned the bowl, agent fell back to
  pixel estimates). Verified in train/spatial_t22_i3: plate now found at ~1-2 cm of its body position.
- Re-split threshold lowered from length > 2·radius+2 cm to > 1.75·radius: a bowl merged with a
  neighbour (len 0.179, radius 0.08) was not split, and the box was placed 4 cm off (found in testing
  train/goal_t15_i0 seed 2; passes after).

## library/skills/manip.py
- `place` re-measures the destination at the hover automatically when `dest=` is given (radius from
  its size), and rejects a re-measure much lower/smaller than `dest` (an object already inside it).
  Need: spatial_t22_i3_s1 and spatial_t70_i0_s1 (plate moved ~5 cm, no re-measure, bowl on the rim);
  10_t93_i0_s3 (re-measure of the basket returned the first can, soup dropped onto it).
- `pick` re-measure that suddenly grows (> +3 cm length: merged with a neighbour seen from the hover)
  is re-segmented at half height or ignored. Need: store/v2/eval/goal_t5_i0_s3 (bottle merged with the
  bowl, target shifted 6 cm, closed on air, 74 steps lost).

## harness.md
- "Destinations move": measure the destination after the pick in the same script, always `dest=d`,
  use pick/place rather than hand-written go() (spatial_t70_i0_s1 used go() and placed stale).
  Typical script updated accordingly (z_max below the held object).
- Verify: re-measure from scratch, compare to the fresh centre, tilted-on-rim = failure → re-place
  (both spatial failures stopped with 68-94 steps left after comparing to stale estimates).
- Flat-object/`exclude` note; sanity check printouts (h/len) against earlier measures (10_t93_i0_s3).
- Sloped rack recipe: lay the bottle down first, grasp across the body, axis along grooves
  (goal_t39_i0_s2; s1/s3 succeeded with a lying bottle).
- Second object into a container: reuse rim/extents, opposite halves (10_t93_i0_s3).
- Budget: exploration ≤ ~10%, moderate z_travel for neck grasps (goal_t39_i0_s1 slipped on a 26 cm
  lift), stop early if the target is off the table at t0 (goal_t5_i0_s2).

## Tests (rua_rsi.world.practice, --perturb-seed S --move-during S, S = 1,2,3)
- spatial_t22_i3 bowl wall-pinch onto plate, plate measured with the new low-part logic and
  `place(dest=d)` only: 3/3.
- 10_t93_i0 two cans into a moving basket: 3/3.
- goal_t15_i0 box onto a moving bowl (dest measured after the pick): 3/3 after the split-threshold fix.
- Not tested: rack recipe (harness guidance only), drawers/doors/knobs.
