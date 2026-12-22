# v5 — monitor transport retention and follow hinged motion

Parent: v4. Three focused changes; all geometry and routes remain caller-measured. No training identities or coordinates occur in added harness/skill code. Broader record audit: `validation/v5/episode_review.md`.

## Review and prediction calibration

Scores: v0 2/12, v1 0/12 with no_result throughout, v2 3/12, v3 2/12, v4 3/12. v3 and v4 both descend from v2; the v4 changes file's internal version title is stale. Read all available prediction checks. None attributes a held prediction, including a v2 cabinet-transfer attribution that disagrees with the successful episode result. The previous release prediction did not fix the corresponding v4 episode: the helper correctly reported failure, but the live agent overrode it. These records support stronger execution rules, not claims of measured score improvement.

## 1. Guarded carrying and placement

Added `carry(robot, waypoints, hold, ...)`, taking measured free absolute waypoints. It checks opening and quaternion every three control steps, including at the endpoint. Significant width change or unexpected rotation stops motion with the gripper closed. It also stops on blocked/stalled/no-progress movement and preserves a configurable final-phase reserve. It never infers that unchanged width proves a held object, and never automatically releases or replans a route.

`pick` records its post-lift quaternion along with opening. `place` uses guarded movement for its upward/across route, hover, correction and descent; any failed segment prevents subsequent descent/release. Intentional rotation must precede placement, followed by visual retention verification and updated hanging geometry/reference pose. The harness separates withdrawal, base travel and insertion, and requires checks between short loaded base turns; the skill cannot inspect the middle of a base call.

Evidence:
- `store/v4/eval/rc_composite_unseen_CategorizeCondiments_s2009_s0/real/steps/step_014.py`, `step_015.py`, `real/log.jsonl`, `privileged_trace.json`, `real/wrist_s14.png`, `real/wrist_s15.png`, `real/wrist_s18.png`: the second load truly follows the short lift. Opening is .06305 at step 657, .0617 at 677, .0415 at 687 and .0042 at 697; the object is already falling by 697. The long withdrawal continues through 702, followed by base travel to 730 despite an empty grasp. The new guard catches the earlier width collapse and stops the dependent route.
- `store/v4/eval/rc_composite_seen_SetUpCuttingStation_s2010_s0/real/steps/`, `real/log.jsonl`, `privileged_trace.json`: at 849 the tool follows the hand to z=.866, then to z=1.088 at 868. A single 45-step base turn ends at 913 with empty fingers and the tool back at drawer height. This motivates short observed base phases, but is not claimed fixed by the arm-only guard.
- `store/v4/eval/rc_composite_unseen_GatherTableware_s2007_s0/real/steps/step_013.py`–`step_017.py`, logs and trace: substantial pose drift during high/low transfer, only 26 steps left for final placement, partial release and withdrawal. `place` now guards intermediate moves and retains 70 steps before releasing; manual scripts must still obey the phase plan.
- Preservation controls: `store/v4/eval/rc_atomic_PickPlaceCounterToCabinet_s2000_s0/real/steps/step_012.py`, `step_013.py` and trace show successful manual reorientation, lateral withdrawal and settling; `store/v4/eval/rc_composite_seen_StoreLeftoversInBowl_s2011_s0/real/steps/step_001.py`–`step_004.py` complete the two initial transfers. No intentional-rotation controller or valid perception behavior was removed.

Prediction: CategorizeCondiments, if early warning enables supporting/regrasping and completing the remaining insertion. The guard is not an automatic slip recovery; the other long composites retain unresolved prerequisites.

## 2. Bounded pose-following hinge arc

Added `follow_arc(robot, pivot, axis, signed_angle, ...)`. Starting from an already verified grasp, it rotates both finger axes and the full grasp offset around a measured world hinge line. Segments are at most 2 cm and .05 radians. Position/orientation failure, changed contact or exhausted phase budget stops the sequence without releasing. `hand_angle` explicitly measures only hand travel. Short calls require visual confirmation of the intended part before continuing. Existing `pull` docstrings no longer equate low hand progress with a fixture end stop.

Evidence:
- `store/v4/eval/rc_composite_unseen_GatherTableware_s2007_s0/real/steps/step_008.py`, `step_010.py`, `real/log.jsonl`, `privileged_trace.json`, `real/wrist_s8.png`, `real/wrist_s10.png`: first arc translates with fixed hand orientation and ends at .001 opening. After remeasurement/regrasp, adding rotation to each arc segment retains .01783 opening through step 556. This within-episode contrast motivates a general helper.
- `store/v4/eval/rc_composite_unseen_SeparateFreezerRack_s2006_s0/real/steps/step_005.py`, `step_015.py`, logs and trace: unguarded/poorly modeled continuation ends empty without any payload transfer. Measuring the hinge and checking the part remain caller responsibilities.
- `store/v3/eval/rc_atomic_CloseToasterOvenDoor_s2002_s0/real/steps/`, logs, final images and `notes.md`: successful closure used coupled arc motion followed by an exterior push and opaque-frame depth verification. Preserve pushing and final seating checks; the arc helper is not a universal close procedure.
- `store/v4/eval/rc_atomic_TurnOnSinkFaucet_s2004_s0/real/steps/step_028.py`–`step_030.py`: successful short coupled rotation/translation and withdrawal support retaining manual small-radius controls rather than forcing every articulation through the new bar-grasp helper.

No whole-episode success prediction: better hinge motion does not resolve the recorded approach, inventory, reach and final-seating problems.

## 3. Finish a reachable exit

Strengthened the first-read rule and final verification instructions: failed exits are unfinished work. If an upward exit stalls, use a measured lateral corridor toward a previously reached free pose and park outside the handled area's footprint, then inspect again. A load staying behind after a short lift does not excuse an incomplete exit. Unified the final-placement reserve at 70 steps rather than retaining a contradictory 40-step recommendation.

Evidence:
- `store/v4/eval/rc_atomic_PickPlaceCounterToStove_s2001_s0/real/steps/step_004.py`, `real/log.jsonl`, `privileged_trace.json`, `real/wrist_s4.png`, `agent_events.jsonl`: correct release, but upward retreat stalls at z=1.126 (205→215 gains less than 1 mm). Helper returns `retreated=False`; agent calls this ample clearance and ends with 777 steps unused. Final object is centered at the destination, hand-to-object-center distance about .173 m. The exact failing predicate is unavailable, so this is an exit hypothesis, not a claimed benchmark distance threshold.
- Same pattern in `store/v2/eval/rc_atomic_PickPlaceCounterToStove_s2001_s0/` and `store/v3/eval/rc_atomic_PickPlaceCounterToStove_s2001_s0/`: notes claim completion after an unreached upward exit, while results fail.
- Successful alternative in `store/v4/eval/rc_atomic_PickPlaceCounterToCabinet_s2000_s0/real/steps/step_012.py`: an explicit measured lateral release route reaches and leaves the object supported after the later wait.

Prediction: PickPlaceCounterToStove. Unlike the previous change, this explicitly forbids overriding the failed exit and directs a different reachable route; it still needs a new evaluation to establish the cause.

## Validation

- `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/workspace/candidate ./py validation/v5/test_skills.py`: 10 tests pass. Independent response model checks signed quaternions, opening loss, progressive recorded slip, orientation drift, budget/no-progress/stall/blocked stops, healthy placement/release and no release after slip. Arc geometry/orientation covers 12 combinations of hinge axis, angle sign and world/base commands; slip/stall/reserve cases stop correctly. `test_skills.log` contains results.
- Direct `world.init` reconstruction fails because stored first frames lack depth arrays (`validation/v5/reconstruction.log`). `build_probe.py` uses the recorded first camera calibration and public state with an explicitly synthetic horizontal support plane and generic payload/support bodies. It is not a reconstruction of kitchen obstacles.
- Floating-gripper MuJoCo pick/guarded-place/release: nominal **169 steps**, success; perturbed start plus target motion during approach **173 steps**, success. Endpoint check verifies footprint, support height, open fingers and separation. `probe_report.json`, `probe_shift_report.json`, and reproducible policy/build/check scripts under `validation/v5/`.
- Floating-gripper hinged-bar physics: grasp, follow -.25 rad, release and retreat **160 steps**; the new arc itself uses **34 steps**. Physical hinge ends at -.2484 rad. `arc_report.json`, `arc.log`, `build_arc_probe.py`, `arc_policy.py`, `arc_check.py`.
- Full PandaOmron initialization was attempted with a writable numba cache and fails because the installed robosuite lacks `load_composite_controller_config` (`validation/v5/arm.log`). Thus arm reach, base collision and held-out performance remain unvalidated. Some renderer cleanup prints EGL shutdown warnings after successful reports; the checks above are from completed policy/physics reports.
- Harness/skills change 178 lines (added plus removed); the harness is 248 lines; static API/import audit recorded in `validation/v5/static_audit.json`. No store or train files changed. No new live benchmark evaluation was run; predictions are prospective.
