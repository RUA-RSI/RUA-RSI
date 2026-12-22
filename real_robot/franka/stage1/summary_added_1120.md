# Stage-1 attempts for the six added Franka tasks (2026-11-20)

Each attempt: one agent, 50 minutes at most (70 for `fruit_basket` and `stack_tableware` in generation 2), the two first
frames and the station's measured calibration. Generation 2 started from the best generation-1 harness of its task.
- **Own world**: the dry run (`test_plan.py`) in the attempt's own world as built and in three perturbed copies (objects
  moved 1-2 cm, the side camera moved up to about 1.5 cm and 1 degree from the measured pose).
- **Layouts**: these tasks change their layout between episodes, so every attempt's dry run was also run in the other
  layouts the attempts built (up to three per world besides the photo's), in its own world and in all other worlds of the
  task, judged by that world's success check with the side camera perturbed. Layouts that already meet the goal before
  any motion are left out (for `dice_plates`, the photo's layout: four plates, the die shows four).
- **Chosen**: the most successes over own world and layouts; ties go to the later generation, then to Opus.

## cup_pairs

| attempt | gen | model | minutes | own world | own layouts | other layouts | chosen |
|---|---|---|---|---|---|---|---|
| cup_pairs_opus_g2_1 | 2 | Opus 5.5 | 30 | 4/4 | 4/4 | 9/43 | **yes** |
| cup_pairs_opus_b0 | 1 | Opus 5.5 | 50 | 4/4 | 4/4 | 9/43 |  |
| cup_pairs_opus_g2_2 | 2 | Opus 5.5 | 18 | 4/4 | 4/4 | 7/43 |  |
| cup_pairs_opus_a0 | 1 | Opus 5.5 | 22 | 3/4 | 0/4 | 11/43 |  |
| cup_pairs_opus_g2_0 | 2 | Opus 5.5 | 31 | 2/4 | 0/3 | 11/44 |  |
| cup_pairs_astra_g2_2 | 2 | GPT-6 Astra | 38 | 1/4 | 0/4 | 10/43 |  |
| cup_pairs_opus_b1 | 1 | Opus 5.5 | 40 | 3/4 | 0/4 | 5/43 |  |
| cup_pairs_astra_g2_1 | 2 | GPT-6 Astra | 38 | 2/4 | 1/4 | 1/43 |  |
| cup_pairs_astra_g2_0 | 2 | GPT-6 Astra | 35 | 1/4 | 0/4 | 2/43 |  |
| cup_pairs_astra_a0 | 1 | GPT-6 Astra | 42 | 1/4 | 0/4 | 1/43 |  |
| cup_pairs_astra_a1 | 1 | GPT-6 Astra | 39 | 2/4 | 0/4 | 0/43 |  |
| cup_pairs_astra_a2 | 1 | GPT-6 Astra | 39 | 0/4 | 1/4 | 0/43 |  |

## dice_plates

| attempt | gen | model | minutes | own world | own layouts | other layouts | chosen |
|---|---|---|---|---|---|---|---|
| dice_plates_opus_g2_1 | 2 | Opus 5.5 | 19 | 4/4 | 0/3 | 3/30 | **yes** |
| dice_plates_opus_a0 | 1 | Opus 5.5 | 31 | 4/4 | 0/3 | 3/30 |  |
| dice_plates_opus_b0 | 1 | Opus 5.5 | 35 | 4/4 | 0/2 | 3/31 |  |
| dice_plates_astra_a2 | 1 | GPT-6 Astra | 28 | 4/4 | 2/4 | 1/29 |  |
| dice_plates_opus_g2_0 | 2 | Opus 5.5 | 13 | 4/4 | 0/3 | 2/30 |  |
| dice_plates_opus_g2_2 | 2 | Opus 5.5 | 22 | 4/4 | 0/3 | 2/30 |  |
| dice_plates_astra_g2_0 | 2 | GPT-6 Astra | 33 | 4/4 | 0/3 | 2/30 |  |
| dice_plates_astra_g2_1 | 2 | GPT-6 Astra | 38 | 4/4 | 0/2 | 2/31 |  |
| dice_plates_astra_g2_2 | 2 | GPT-6 Astra | 27 | 4/4 | 0/3 | 2/30 |  |
| dice_plates_opus_b1 | 1 | Opus 5.5 | 50 | 0/4 | 2/3 | 4/30 |  |
| dice_plates_astra_a0 | 1 | GPT-6 Astra | 35 | 4/4 | 0/0 | 2/33 |  |
| dice_plates_astra_a1 | 1 | GPT-6 Astra | 38 | 0/4 | 0/4 | 0/29 |  |

## fruit_basket

| attempt | gen | model | minutes | own world | own layouts | other layouts | chosen |
|---|---|---|---|---|---|---|---|
| fruit_basket_opus_g2_1 | 2 | Opus 5.5 | 18 | 0/4 | 3/4 | 2/35 | **yes** |
| fruit_basket_opus_g2_0 | 2 | Opus 5.5 | 21 | 0/4 | 1/4 | 3/35 |  |
| fruit_basket_opus_g2_2 | 2 | Opus 5.5 | 16 | 0/4 | 0/1 | 2/38 |  |
| fruit_basket_astra_g2_1 | 2 | GPT-6 Astra | 50 | 0/4 | 0/2 | 1/37 |  |
| fruit_basket_astra_g2_2 | 2 | GPT-6 Astra | 53 | 0/4 | 0/4 | 1/35 |  |
| fruit_basket_astra_a1 | 1 | GPT-6 Astra | 38 | 0/4 | 1/4 | 0/35 |  |
| fruit_basket_astra_g2_0 | 2 | GPT-6 Astra | 52 | 0/4 | 0/4 | 0/35 |  |
| fruit_basket_opus_a0 | 1 | Opus 5.5 | 37 | 0/4 | 0/2 | 0/37 |  |
| fruit_basket_opus_b0 | 1 | Opus 5.5 | 50 | 0/4 | 0/4 | 0/35 |  |
| fruit_basket_opus_b1 | 1 | Opus 5.5 | 19 | 0/4 | 0/2 | 0/37 |  |
| fruit_basket_astra_a0 | 1 | GPT-6 Astra | 38 | 0/4 | 0/4 | 0/35 |  |
| fruit_basket_astra_a2 | 1 | GPT-6 Astra | 37 | 0/4 | 0/4 | 0/35 |  |

## pen_slots

| attempt | gen | model | minutes | own world | own layouts | other layouts | chosen |
|---|---|---|---|---|---|---|---|
| pen_slots_opus_g2_0 | 2 | Opus 5.5 | 36 | 4/4 | 4/4 | 15/41 | **yes** |
| pen_slots_opus_b0 | 1 | Opus 5.5 | 28 | 2/4 | 3/3 | 14/42 |  |
| pen_slots_opus_g2_1 | 2 | Opus 5.5 | 33 | 2/4 | 4/4 | 12/41 |  |
| pen_slots_opus_g2_2 | 2 | Opus 5.5 | 12 | 4/4 | 4/4 | 10/41 |  |
| pen_slots_opus_b1 | 1 | Opus 5.5 | 36 | 2/4 | 4/4 | 5/41 |  |
| pen_slots_astra_g2_0 | 2 | GPT-6 Astra | 27 | 0/4 | 0/4 | 10/41 |  |
| pen_slots_astra_g2_2 | 2 | GPT-6 Astra | 35 | 0/4 | 0/4 | 8/41 |  |
| pen_slots_astra_g2_1 | 2 | GPT-6 Astra | 36 | 0/4 | 0/4 | 7/41 |  |
| pen_slots_opus_a0 | 1 | Opus 5.5 | 19 | 3/4 | 3/4 | 0/41 |  |
| pen_slots_astra_a0 | 1 | GPT-6 Astra | 38 | 1/4 | 1/3 | 1/42 |  |
| pen_slots_astra_a1 | 1 | GPT-6 Astra | 37 | 0/4 | 0/3 | 0/42 |  |
| pen_slots_astra_a2 | 1 | GPT-6 Astra | 38 | 0/4 | 0/4 | 0/41 |  |

## stack_tableware

| attempt | gen | model | minutes | own world | own layouts | other layouts | chosen |
|---|---|---|---|---|---|---|---|
| stack_tableware_opus_g2_0 | 2 | Opus 5.5 | 30 | 0/4 | 0/1 | 0/30 | **yes** |
| stack_tableware_opus_g2_1 | 2 | Opus 5.5 | 20 | 0/4 | 0/3 | 0/28 |  |
| stack_tableware_opus_g2_2 | 2 | Opus 5.5 | 29 | 0/4 | 0/1 | 0/30 |  |
| stack_tableware_astra_g2_0 | 2 | GPT-6 Astra | 54 | 0/4 | - | - |  |
| stack_tableware_astra_g2_1 | 2 | GPT-6 Astra | 39 | 0/4 | 0/4 | 0/27 |  |
| stack_tableware_astra_g2_2 | 2 | GPT-6 Astra | 39 | 0/4 | 0/3 | 0/28 |  |
| stack_tableware_opus_a0 | 1 | Opus 5.5 | 41 | 0/4 | 0/3 | 0/28 |  |
| stack_tableware_opus_b0 | 1 | Opus 5.5 | 39 | 0/4 | 0/1 | 0/30 |  |
| stack_tableware_opus_b1 | 1 | Opus 5.5 | 34 | 0/4 | 0/3 | 0/28 |  |
| stack_tableware_astra_a0 | 1 | GPT-6 Astra | 36 | 0/4 | 0/4 | 0/27 |  |
| stack_tableware_astra_a1 | 1 | GPT-6 Astra | 39 | 0/4 | 0/4 | 0/27 |  |
| stack_tableware_astra_a2 | 1 | GPT-6 Astra | 37 | 0/4 | 0/4 | 0/27 |  |

## toast_plates

| attempt | gen | model | minutes | own world | own layouts | other layouts | chosen |
|---|---|---|---|---|---|---|---|
| toast_plates_opus_g2_0 | 2 | Opus 5.5 | 50 | 3/4 | 3/4 | 5/32 | **yes** |
| toast_plates_opus_g2_1 | 2 | Opus 5.5 | 25 | 3/4 | 1/3 | 6/33 |  |
| toast_plates_opus_b0 | 1 | Opus 5.5 | 34 | 3/4 | 1/3 | 5/33 |  |
| toast_plates_opus_a0 | 1 | Opus 5.5 | 49 | 2/4 | 4/4 | 2/32 |  |
| toast_plates_opus_g2_2 | 2 | Opus 5.5 | 15 | 2/4 | 1/2 | 2/34 |  |
| toast_plates_astra_g2_0 | 2 | GPT-6 Astra | 25 | 0/4 | 0/3 | 1/33 |  |
| toast_plates_opus_b1 | 1 | Opus 5.5 | 46 | 0/4 | 0/2 | 1/34 |  |
| toast_plates_astra_a0 | 1 | GPT-6 Astra | 39 | 0/4 | 0/3 | 1/33 |  |
| toast_plates_astra_a1 | 1 | GPT-6 Astra | 36 | 0/4 | 0/4 | 1/32 |  |
| toast_plates_astra_g2_1 | 2 | GPT-6 Astra | 37 | 0/4 | 0/3 | 0/33 |  |
| toast_plates_astra_g2_2 | 2 | GPT-6 Astra | 36 | 0/4 | 0/3 | 0/33 |  |
| toast_plates_astra_a2 | 1 | GPT-6 Astra | 36 | 0/4 | 0/2 | 0/34 |  |

`-` under layouts: the attempt finished after the layout test had run (it scored 0/4 in its own world).
