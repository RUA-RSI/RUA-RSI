# v9 (from v7): measured hang of held objects, stop on stalled carries, fixed pinch wall

1. **`pick` measures how low the held object really hangs** (`manip.held_bottom_below`, after the lift,
   agentview depth in the object's column above its old top; only increases `bottom_below_eef`, ≤ 8 cm).
   store/v7/eval/pro_spatial_swap_t6_i0_s0 (privileged trace): bowl grasped at eef 0.920 with
   bottom_below_eef 0.019, but during the carry its origin was 0.045 below the eef and tilted; its low
   side hit the 1.127 m cabinet top (agentview_s2.png) and the carry stalled; budget ran out.
   store/v7/eval/pro_spatial_task_t1_i0_s0: `place` BLOCKED 3.7 cm above the plate for the same reason
   (wall-pinched bowl hung tilted), costing a manual release. Same pattern in v3/v5/v6/v8 of swap_t6.
2. **`place` stops on a stalled carry** (`CARRY STALLED`, no descent) and adds 2 cm carry margin for
   off-centre grasps. In v7 swap_t6, after `travel` stalled 30 cm short, place still descended onto the
   cabinet at the stalled xy (steps 111->131 of the trace) and then reported BLOCKED: 20 steps wasted.
3. **`pick(offset="auto")` keeps the first wall** chosen by `pinch_side` at the re-measures.
   store/v7/eval/max_10_t0_i0_s0 step 2: the re-measure flipped the +y wall to the -y wall, the hand
   moved 9 cm sideways at the hover, the descent knocked the mug (trace: mug moved 4 cm at step 177).
4. **`pick` skips `open_gripper` when already open** (8 steps; the 220-step episodes had none spare).
5. harness: tall obstacle beside the carry line -> L-shaped route on the free side, pinch the wall that
   puts the hanging object away from the obstacle, plan before the pick (swap_t6, all versions);
   handles are not seen by `pinch_side` (max_10_t0_i0 notes: handle biases the centre ~1 cm).
