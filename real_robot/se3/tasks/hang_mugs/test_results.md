# Stage-1 test results

**No end-to-end hanging rehearsal succeeded.** The final four rehearsals complete their nominal movement sequence and return both empty/open arms to the recorded start, but the independent hanging check is false. Do not run their assumed insertion/release sequence unattended on hardware. The hardware harness requires camera decisions, current held-handle measurements and current peg measurements that this automated rehearsal does not supply.

## Final reproducible runs

```bash
./py -m rua_rsi.se3.world --scene scene.xml --compare
./py -m rua_rsi.se3.world --scene scene.xml --policy test_plan.py --check success.py --video practice.mp4
./py -m rua_rsi.se3.world --scene scene.xml --policy test_plan.py --check success.py --video practice_seed1.mp4 --perturb-seed 1
./py -m rua_rsi.se3.world --scene scene.xml --policy test_plan.py --check success.py --video practice_seed2.mp4 --perturb-seed 2
./py -m rua_rsi.se3.world --scene scene.xml --policy test_plan.py --check success.py --video practice_seed3.mp4 --perturb-seed 3
./py test_skills.py
```

`run_trials.py` runs the four policy rehearsals. All robot control in stage 1 was through these simulated worlds; no hardware was contacted.

| World | Control steps | Script outcome | Hanging contract |
|---|---:|---|---|
| Nominal | 659 | Finished; both arms home | False |
| Perturbation 1 | 665 | Finished; both arms home | False |
| Perturbation 2 | 670 | Finished; both arms home | False |
| Perturbation 3 | 655 | Finished; both arms home | False |

No checker exception occurred. These step counts are about 18–19% of 3600, below the requested 60% ceiling, but do not include additional camera-view moves/recovery that a real agent will need. The harness budgets those separately, aiming at 1310–1910 steps with a home reserve.

The final policy uses **current wrist RGB** to select a round-rim candidate at the model's known 0.08 m rim height, then calls `measure`/`pixel_to_plane` on that current image. Peg locations and held-handle features remain **explicit nominal hypotheses**. This is why it is a useful motion/measurement test but not proof of a complete hardware procedure. The real agent must replace both kinds of nominal geometry using the measurement phases in the harness.

## Findings that changed the harness

- A straight-down left survey at `(0.19,-0.14,0.28)` failed with about 31 mm error; the same target with tilt 0.26 reached with 4.6 mm error in 20 steps. The skills now default to the documented 15-degree tilt.
- High direct transport was not reliably reachable: a left z=0.36 probe missed by about 43 mm, and a right lift at x=0.34,z=0.30 missed by about 44 mm. The revised route uses z≈0.28 outside the rack, and moves the right mug outward then toward its base before the high lift.
- Several `planned=False` reports still ended within 2–6 mm of the requested tool point. The harness requires inspection of those actual poses, not automatic retries or uncritical continuation.
- Exterior body grasps lifted mugs in the model, but the held transform changed by centimetres during transport/reorientation. A nominal tool-to-handle offset could put the **body** against the peg during preinsert descent. The rack then translated/rotated without a motion failure. The harness now requires current held geometry and a rack-motion check before insertion.
- A rear-rim grasp probe changed the mug's orientation substantially. It is documented as an alternative requiring its own lift/pose checks, not a simple substitute for body grasp parameters.
- A 10 cm release retreat crossed a reach limit. The nominal retreat is now 6 cm, with actual clearance checked before leaving.
- A first world handle model intruded into the cup interior. Its attachment was corrected while preserving approximate image extent. No skill was given a compensating offset from the world's contact state.
- Monocular circular-rim fits could have ambiguous height, even with high contrast. The final rim candidate fit holds the height fixed. On hardware, determine height first from exact-pose wrist stereo or other verified geometry.
- Before live rim selection, two shifted worlds stopped during descent (209 and 387 steps). After live selection, all four complete the route. This validates the benefit of remeasuring initial mug xy; it does **not** validate nominal peg or post-grasp geometry.
- Lower side pegs can touch a mug swinging from an upper side peg. Clearance must include the final swing volume, not only the upright held cup. An already-threaded front/back fixture avoided that interference.

## Independent checker validation

`success.py` uses physics/body truth **only for evaluation**, never to give coordinates to the policy. It requires two distinct peg assignments, peg centerlines crossing the actual inner handle apertures, handle–peg contact, no alternative table/base/body/gripper support, an upright rack, open grippers, and both arms near the recorded start. These conditions must persist for 30 consecutive control steps. Swinging or rotation alone is not a failure.

A separate fixture starts both mugs already threaded onto front/back pegs, without hidden joints or supports and with the arms home. It passed at step 29 and remained suspended through the 400-step run. This tests that the checker can recognize a true hang; it is **not a placement-policy success** and is not the task's initial scene.

Fixture reproduction from `/workspace`:

```bash
./py -m rua_rsi.se3.world --scene experiments/fixtures/scene_success_fixture.xml --policy experiments/scripts/wait_plan.py --check success.py --video experiments/fixtures/fixture.mp4
```

Earlier fixtures with an upper-side hanging mug touching a lower peg, a dropped second mug, or mugs on the table were rejected. The final actual-task runs are also rejected despite finishing their scripts and returning home.

`test_skills.py` passes deterministic checks for current-frame plane measurement, stereo from two exact wrist poses, loop-plane geometry, insertion axis/sign, support height, bounded `move_to` calls, and minimum tool separation. Import/docstring/artifact checks and Python compilation also passed.

## World fidelity and limitations

Initial comparisons were generated and viewed for all three cameras. The overhead arrangement, circular rack base/post/pegs, and right wrist cup/handle have approximate image agreement; left wrist is effectively empty at t0 in both. Whole-image RGB differences (about 90–96/255) mostly reflect the omitted room and different lighting, and are not object-position error estimates.

The world uses a 17.6 cm base, 25.2 cm post top, upper side pegs at 23 cm, lower side pegs at 12 cm, front/back pegs at 20 cm, and about 8 cm tall hollow mugs. Six pegs are a **hypothesis**, not a confident count from the photos. The modeled inner handle aperture is about 26×46 mm. Mug masses are about 245 g and rack mass about 1 kg; mass/friction are assumptions, not recovered image facts. Exact handle curvature, peg slope/retention, rack stability and the grasp transform remain unvalidated.

`frames/` retains the original recordings/calibration/state and enlarged real-image evidence. Earlier probes and diagnostic captures are archived under `experiments/`; the real agent should read `harness.md` first, not those abandoned nominal scripts.
