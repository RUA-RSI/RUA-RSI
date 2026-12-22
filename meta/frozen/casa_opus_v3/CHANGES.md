# v3 (from v2): pruning pass — 1065 → 903 lines (85%), one bug fix, no new behaviour

Usage was counted over every v1/v2 script (`real/steps/*.py`) and over the skills' own printouts in the
tool results of `agent_events.jsonl`.

## Removed code that never helped (manip.py 322 → 212 lines)
- **`pinch_side` and `pick(offset="auto")`** (~45 lines): no v1/v2 script used it. It last ran in
  store/v0/eval/rc_composite_unseen_GatherTableware_s2007_s0, which failed. The v2 wall-pinch grasp in
  store/v2/eval/rc_composite_unseen_GatherTableware_s2007_s0 was a manual `yaw` + `offset`, so the
  harness now describes only the manual pinch.
- **`held_bottom_below`** (post-lift hang measurement): its "held object hangs" message never printed
  in any v1/v2 episode. The harness keeps the lesson as a margin for `z_travel` (2-4 cm).
- **`path_top`** (automatic carry height): it fired once, in
  store/v2/eval/rc_composite_seen_StoreLeftoversInBowl_s2011_s0, which failed. `place` now carries at
  the current height (≥ 9 cm above the release height), and the harness says to pass `z_travel` over
  tall things. The 10-line L-route procedure is cut to 3 lines.
- **`place` re-measure rejection**: it never fired ("re-measure rejected" printed 0 times). The
  dest re-measure itself (including the circle re-fit used by the successful
  store/v2/eval/rc_atomic_PickPlaceCounterToStove_s2001_s0) stays.
- **`lift_to`, `travel` wrapper, `base_to_world` export, `hand_tilt_deg`**: never called by agents.
  They are folded into their callers.

## Bug fix (not new behaviour): `tilt_to` keeps the gripper as it is
The default `grip=-1` opened the gripper. In store/v2/eval/rc_atomic_PickPlaceCounterToCabinet_s2000_s0
it dropped a grasped object, which fell over and cost the episode. The notes of
PickPlaceToasterToCounter_s2003 and TurnOnSinkFaucet_s2004 (v2) also warn about it. Now
`grip=None` means: closed if `gripper_command` is "closed", else open. `drive` uses the same rule.

## Harness (237 → 197 lines): merged duplicates, dropped single-scene items
- The budget rules (B, §0 cost, §6 "keep ≥ 90 steps") are merged into one line. The turn rate is
  0.02-0.06 rad/step: GatherTableware_s2007 (v2) measured 0.02.
- The survey rule appeared three times (B, §2.1, §6) and the retreat rule four times; each is now
  stated once or twice.
- The faucet paragraph is now a general "lever with two joints" rule (the v1/v2 predictions for it
  held 0/2).
- Dropped: long thin tools, the rack-for-lying-bottles item, the handle-bias and mug-specific lines
  (merged into one wide-rim pinch item), the camera-offset detail, "Disappeared", and the
  frame-sequence comparison.
- CARRY STALLED and `go: stopped` now say these are often just a slow arm near the reach limit. In
  PickPlaceCounterToStove_s2001 (v2, a success) two short `go` legs finished the carry, and five v2
  notes report the same.

## Testing
No physics world could be built: the episode records have no depth `.npy` files, which
`rua_rsi.world.init` needs. Against a mock robot (flat counter, one box, top-down depth camera),
`pick` (centred and with an offset), `place` (with and without `dest`), `drive` (levelling with
the gripper closed), `tilt_to` (keeps it closed while holding, open after release) and
`retreat_from` (0.32 m) all ran without errors.
