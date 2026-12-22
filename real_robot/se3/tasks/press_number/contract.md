# Success Contract

## 1. Goal Condition

### In the Task's Own Terms
"Two of the three buttons have a number card behind them. Press each of those two buttons as many times as its card shows, the left one first, and press the third button (the confirm button, the one without a card) once after each of the two; then bring both arms back to their start pose."

From the scene (`frames/topdown_t0.png`, `frames/wrist_left_t0.png`, `frames/wrist_right_t0.png`):
- **Left button** (light-green cap, at approx. `[0.341, -0.011, 0.048]`): has the wooden digit card **`9`** behind it.
- **Middle button** (teal/cyan cap, at approx. `[0.345, -0.315, 0.048]`): has the wooden digit card **`1`** behind it.
- **Right button** (blue cap, at approx. `[0.327, -0.636, 0.048]`): has **no card** behind it (the confirm button).

Therefore, the required sequence of button presses is:
1. Press **left_button** (green) **9 times**.
2. Press **right_button** (blue, confirm) **1 time**.
3. Press **middle_button** (teal) **1 time**.
4. Press **right_button** (blue, confirm) **1 time**.
5. Bring **both arms** back to their folded start (home) pose (`go_home`).

### Measurable Version Checked in the World (`success.py`)
- Each button (`left_button`, `middle_button`, `right_button`) has a vertical slide joint (`*_button_press`) with range `[-0.006, 0]` m.
- A press event on a button is registered with hysteresis when its slide joint displacement `qpos` drops below `-0.0020` m (cap pushed down by at least 2.0 mm) and subsequently returns above `-0.0008` m (cap released).
- Every press event is appended to an ordered history list `events`.
- At the end of the episode, the event sequence must exactly equal:
  `["left"]*9 + ["right"] + ["middle"] + ["right"]` (12 total presses in this exact order).
- Both arms must be at rest near their start poses:
  - `left` arm tool point within 5 cm of `[0.254, -0.009, 0.169]` (`z > 0.12` m),
  - `right` arm tool point within 5 cm of `[0.255, -0.606, 0.153]` (`z > 0.12` m).

### How the Stage-2 Agent Sees It in the Real Cameras and State
- During each press phase, `press_button_times` records `bottom_z` and `top_z` from `robot.state()[arm]["eef_pos"]` for every stroke:
  - `bottom_z <= 0.052` m (typically `0.036 - 0.046` m, where the closed fingertips at `z = eef_z - 0.002` m depress the cap at `z = 0.048` m down to its mechanical stop),
  - `top_z >= 0.068` m (typically `0.082` m between presses, `0.14` m after the last press),
  - `xy_error_m <= 0.020` m from the wrist-measured button centre.
- In the wrist camera and `topdown` camera after each phase, the button cap remains unshifted, upright, and undamaged, and the active arm is hovering cleanly above the button (`z ~ 0.14` m).
- After the final phase (`return_arms_home`), `robot.state()` shows both grippers open at `x ~ 0.25` m, `z ~ 0.15-0.17` m, matching `frames/topdown_t0.png`, `frames/wrist_left_t0.png`, and `frames/wrist_right_t0.png`.

## 2. When It Must Hold & Terminal Failure Conditions
- The condition must hold at the end of the final phase with the robot stationary at home, within the 2400-step budget.
- **Irreversible failures to avoid**:
  - Pressing a button **more times than its card shows** (e.g., 10 presses on `left_button` or 2 presses on `middle_button`).
  - Pressing the buttons **out of order** (e.g., pressing `middle_button` before confirming `left_button`, or pressing `right_button` before finishing all 9 presses of `left_button`).
  - Sweeping an arm sideways at low height (`z < 0.08` m) and accidentally brushing/pressing a neighbouring button.

## 3. What Does Not Count
- A script finishing without raising a Python exception.
- Moving above a button without descending low enough (`bottom_z > 0.052` m) to depress the cap.
- Descending once and holding down without retracting above the cap (`top_z >= 0.068` m) between consecutive presses (holding a button down for 9 steps is 1 press, not 9 presses).
- Completing the presses but leaving an arm hovering over the table instead of returning both arms to their start pose.
