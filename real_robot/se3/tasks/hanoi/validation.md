# Validation record

Preparation used only the supplied RGB frames, camera/state JSON, robot API, and the documented world/geometry CLI. No real robot was contacted. The first complete harness, goal file and skills were written before simulation testing.

## Geometry and model

`scene.xml` models a movable 264×64×12 mm wooden board, five pegs, and separate red/purple/teal annular pieces (convex wedge meshes leave actual central holes). The board is approximately x=.490, y=-.275; the stack is near y=-.281. Peg radius is an assumed 4 mm, hole radius an assumed 6 mm, and each piece is 9 mm thick. These dimensions and friction are approximations, not measurements precise enough to guarantee a real fit.

`compare_topdown.png`, `compare_wrist_left.png`, `compare_wrist_right.png` show real | simulated | difference. The board and pegs roughly align in both wrist views; shape orientation, width and thickness remain imperfect. S triangulates to roughly (.490,-.281,.040) from the two wrist views, with a 9 mm closest-ray gap. Projection of the modeled source tip is around (581,225) left wrist and (12,201) right wrist, compared with manually selected (581,221)/(13,206). Overhead projection is around (308,222), versus the real source tip around (305,207). The overhead discrepancy is retained rather than moving the objects away from the better wrist evidence.

Original and enlarged real regions are in `frames/`; no task digits were inferred. Table/room appearance is not fitted. The scene was not given artificial grasp attachments, welds, enlarged peg clearance after contact failures, or friction changes to force a successful run.

## Runs and findings

|Run|Result|Consequence for real procedure|
|---|---|---|
|Initial upright scout, `practice.log`|Stopped after 20 steps, planned=False|Do not descend after a reach failure.|
|Reach probes, `reach*.log`, `tilt.log`|Upright/high source positions fail; actual yaw sometimes misses commanded yaw even when position is reached|Check actual orientation and fingers, not only reached.|
|`high_view.log`|Source (.49,-.281,.22), tilt=.70 reached with about 1.6 mm settled position error in that run|Use large tilt for noncontact measurement, retreat before restoring transfer tilt.|
|Early transfer rehearsals (`practice_v2`–`practice_v4`)|Settling-height mismatch, empty/edge grasps, slips, board movement, missed seating; no complete success|Separate open descent from closing; guard actual Z; check extraction and every released stack before advancing.|
|Final nominal rehearsal, `practice_final.log` / `.mp4`|190 steps, stopped on collapsed opening during the first 10 mm test lift; success=False; no checker API error|Stop before lateral carry, locate slipped piece, repair from live images. Full physical transfer reliability remains unproven.|
|`--perturb-seed 1`|57 steps, source peg not found enclosed in teal; halted before contact|Missing visual evidence is a measurement failure, not permission to use a stale coordinate.|
|`--perturb-seed 2`|57 steps, same source-cap detection failure; halted before contact|Reframe and manually inspect the hole/cap.|
|`--perturb-seed 3`|57 steps, source measured near (.474,-.254); D was near image edge and not detected; halted before contact|Move the noncontact viewing pose to put all needed features in frame.|

The built-in perturbation moves loose bodies independently. In seed 1, board center at step 1 was about (.494,-.291), while red/purple/teal centers were approximately (.501,-.276), (.484,-.274), (.494,-.277). This breaks the original coaxial peg stack before manipulation. `initial_seed1_wrist_left.png` shows the hole no longer centered on its source peg. Thus these runs test detection of changed/misaligned initial conditions; they do not demonstrate robustness to a coherent 1–2 cm board translation. Do not change the real grasp procedure solely to compensate for these invalidated initial arrangements.

The rehearsal contains all seven transfers and every motion/measurement phase from the harness, but halts on its available checks. It cannot perform the real agent's manual two-camera checks, identify all contact failures, or certify a placement from pixels. Its optional cap/color algorithms are only suggestions on real RGB. The harness asks the stage-2 agent to inspect each phase and perform explicit repairs. No unattended successful run or complete-plan measured step total is claimed.

## Checker and logic validation

`./py check_contract_test.py` passed: initial source stack is not completion; a stable released destination stack succeeds only after a dwell; a larger-on-smaller violation remains a failure after restoring order; moving the board and multiple pieces together is rejected. `success.py` uses the world's public body positions/quaternions, TCP positions and step counter. It checks the final stack in board coordinates and keeps a permanent failure latch. Contact/order monitoring is geometric, so the real camera ledger remains necessary.

The recovery planner was checked against the initial three-peg problem: it returns the specified seven moves and rejects an already illegal ledger. It does not judge reachability or locate missing pieces.

Reproduce the main checks from `/workspace`:
```bash
./py -m rua_rsi.se3.world --scene scene.xml --compare
./py -m rua_rsi.se3.world --scene scene.xml --policy test_plan.py --check success.py --video practice_final.mp4
./py -m rua_rsi.se3.world --scene scene.xml --policy test_plan.py --check success.py --perturb-seed 1 --video practice_seed1.mp4
./py check_contract_test.py
```

Nominal phase arithmetic suggests roughly 1,600–2,700 steps plus repairs, under the desired 3,360 target, but this is a projection, not a full successful rollout. The real priorities are independent live wrist measurements, one-layer clearance, preserved possession after lifting, and correct stable placement before the next ledger entry.
