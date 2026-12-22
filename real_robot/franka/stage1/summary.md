# Stage-1 attempts for the Franka tasks (2026-11-02/03)

Each attempt: one agent, 50 minutes at most, only the two first frames. **Own world**: its dry run (`test_plan.py`) in its own
world as built and in three perturbed copies (objects moved 1-2 cm, the side camera moved up to 6 cm / 4 deg from its
estimate; generation 1 was scored with smaller camera shifts). **Other worlds**: its dry run in every other attempt's world
of the same task (independently built from the same frames), judged by that world's own success check, with that world's
side camera perturbed. Generation 2 started from the best generation-1 harness of its task.

## cube_order

| attempt | gen | model | minutes | own world | other worlds | in Opus-built worlds |
|---|---|---|---|---|---|---|
| cube_order_opus_g2_2 | 2 | Opus 5.5 | 13 | 4/4 | 17/17 | 8/8 |
| cube_order_opus_g2_0 | 2 | Opus 5.5 | 5 | 4/4 | 16/17 | 8/8 |
| cube_order_astra_g2_2 | 2 | GPT-6 Astra | 24 | 4/4 | 15/17 | 9/9 |
| cube_order_opus_g2_1 | 2 | Opus 5.5 | 8 | 4/4 | 15/17 | 8/8 |
| cube_order_opus_b0 | 1 | Opus 5.5 | 19 | 4/4 | 14/17 | 8/8 |
| cube_order_astra_g2_0 | 2 | GPT-6 Astra | 31 | 4/4 | 11/17 | 6/9 |
| cube_order_astra_g2_1 | 2 | GPT-6 Astra | 27 | 3/4 | 7/17 | 6/9 |
| cube_order_opus_b1 | 1 | Opus 5.5 | 17 | 4/4 | 7/17 | 3/8 |
| cube_order_astra_a2 | 1 | GPT-6 Astra | 20 | 4/4 | 4/17 | 2/9 |
| cube_order_astra_b1 | 1 | GPT-6 Astra | 12 | 4/4 | 2/17 | 1/9 |
| cube_order_opus_a0 | 1 | Opus 5.5 | 23 | 4/4 | 2/17 | 1/8 |
| cube_order_astra_a1 | 1 | GPT-6 Astra | 28 | 4/4 | 1/17 | 0/9 |
| cube_order_opus_a1 | 1 | Opus 5.5 | 22 | 4/4 | 1/17 | 1/8 |
| cube_order_astra_a0 | 1 | GPT-6 Astra | 28 | 0/4 | 0/17 | 0/9 |
| cube_order_astra_b0 | 1 | GPT-6 Astra | 16 | 4/4 | 0/17 | 0/9 |
| cube_order_astra_b2 | 1 | GPT-6 Astra | 22 | 2/4 | 0/17 | 0/9 |
| cube_order_opus_a2 | 1 | Opus 5.5 | 43 | 4/4 | 0/17 | 0/8 |
| cube_order_opus_b2 | 1 | Opus 5.5 | 18 | 4/4 | 0/17 | 0/8 |

## cube_bowl

| attempt | gen | model | minutes | own world | other worlds | in Opus-built worlds |
|---|---|---|---|---|---|---|
| cube_bowl_opus_g2_0 | 2 | Opus 5.5 | 10 | 4/4 | 8/17 | 7/8 |
| cube_bowl_opus_g2_1 | 2 | Opus 5.5 | 12 | 4/4 | 8/17 | 7/8 |
| cube_bowl_opus_g2_2 | 2 | Opus 5.5 | 33 | 4/4 | 7/17 | 6/8 |
| cube_bowl_astra_g2_0 | 2 | GPT-6 Astra | 40 | 2/4 | 6/17 | 6/9 |
| cube_bowl_astra_g2_1 | 2 | GPT-6 Astra | 31 | 4/4 | 5/17 | 5/9 |
| cube_bowl_opus_b2 | 1 | Opus 5.5 | 25 | 4/4 | 5/17 | 4/8 |
| cube_bowl_opus_b1 | 1 | Opus 5.5 | 34 | 4/4 | 4/17 | 3/8 |
| cube_bowl_astra_b1 | 1 | GPT-6 Astra | 28 | 4/4 | 3/17 | 3/9 |
| cube_bowl_astra_b2 | 1 | GPT-6 Astra | 18 | 4/4 | 3/17 | 0/9 |
| cube_bowl_opus_b0 | 1 | Opus 5.5 | 21 | 4/4 | 3/17 | 2/8 |
| cube_bowl_astra_b0 | 1 | GPT-6 Astra | 13 | 3/4 | 2/17 | 1/9 |
| cube_bowl_opus_a1 | 1 | Opus 5.5 | 31 | 4/4 | 2/17 | 2/8 |
| cube_bowl_opus_a0 | 1 | Opus 5.5 | 50 | 4/4 | 1/17 | 1/8 |
| cube_bowl_opus_a2 | 1 | Opus 5.5 | 38 | 4/4 | 1/17 | 1/8 |
| cube_bowl_astra_a0 | 1 | GPT-6 Astra | 40 | 0/4 | 0/17 | 0/9 |
| cube_bowl_astra_a1 | 1 | GPT-6 Astra | 38 | 0/4 | 0/17 | 0/9 |
| cube_bowl_astra_a2 | 1 | GPT-6 Astra | 36 | 4/4 | 0/17 | 0/9 |
| cube_bowl_astra_g2_2 | 2 | GPT-6 Astra | 26 | 0/4 | 0/17 | 0/9 |


Note on `cube_bowl`: several GPT-6 Astra worlds judge strictly (for example, a bowl that moves more than 5 mm at any
moment fails the episode for good), so almost no attempt succeeds in them. The last column counts only the worlds Opus
built.

## Stage 2 against the stand-in, with Codex

The chosen hand-overs were run through the same path as on the robot (`./run_trial.sh <task> sim`). A fresh Codex agent
(GPT-6 Astra, on Bedrock) read `harness.md` and ran scripts live, one at a time, in the task's simulated world. The
objects were moved and the side camera was perturbed, by up to 6 cm and 4 degrees from the stage-1 estimate (seeds 5
and 7).

| task | hand-over | seed 5 | seed 7 |
|---|---|---|---|
| cube_order | cube_order_opus_g2_2 | success: 10 scripts, 1,730 steps (87 s of robot motion) | success: 9 scripts, 1,707 steps |
| cube_bowl | cube_bowl_opus_g2_0 | success: 11 scripts, 2,616 steps (131 s) | success: 11 scripts, 2,630 steps |

The generation-1 hand-overs (`cube_order_opus_b0`, `cube_bowl_opus_b2`) also succeeded this way with seed 5.

After the last adapter fix (the hand orientation now keeps joint 7 within its limits on large yaw changes), both
hand-overs were run once more this way with seed 9. Both succeeded: `cube_order` with 10 scripts and 2,227 steps,
`cube_bowl` with 11 scripts and 2,617 steps. Their scripted dry runs (`sim-scripted`) also still succeed.
