# Stage-2 Execution Harness: Number-Card Button Sequence

## 1. Scene and Goal

### Objects in the Scene
1. **`left_button` (Light-Green Button)**
   - **Visuals**: Round button (8 cm black base diameter, 6.6 cm light-green cap diameter, cap top at `z = 0.048` m).
   - **Pixel positions at `t0`**: `topdown` `[226, 248]`, `wrist_left` `[316, 325]`.
   - **Estimated World Position**: `[0.341, -0.011, 0.048]` m (measured in `wrist_left`, high confidence ±1 cm).
   - **Associated Card**: Wooden cutout digit **`9`** directly behind it (`topdown` `[236, 212]`, `wrist_left` `[330, 240]`, world `[0.489, -0.033, 0.003]`).
2. **`middle_button` (Teal/Cyan Button)**
   - **Visuals**: Round button (8 cm black base diameter, 6.6 cm teal/cyan cap diameter, cap top at `z = 0.048` m).
   - **Pixel positions at `t0`**: `topdown` `[316, 248]`, left edge in `wrist_left` `[630, 300]`, right edge in `wrist_right` `[4, 288]`.
   - **Estimated World Position**: `[0.345, -0.315, 0.048]` m (medium confidence ±2 cm because only its edges appear in the initial wrist frames; **must be re-measured with a wrist camera in Phase 1**).
   - **Associated Card**: Wooden cutout digit **`1`** directly behind it (`topdown` `[316, 212]`, `wrist_left` `[560, 235]`, `wrist_right` `[75, 225]`, world `[0.477, -0.324, 0.003]`).
3. **`right_button` (Blue Confirm Button)**
   - **Visuals**: Round button (8 cm black base diameter, 6.6 cm blue cap diameter, cap top at `z = 0.048` m).
   - **Pixel positions at `t0`**: `topdown` `[415, 245]`, `wrist_right` `[364, 322]`.
   - **Estimated World Position**: `[0.327, -0.636, 0.048]` m (measured in `wrist_right`, high confidence ±1 cm).
   - **Associated Card**: **None** (empty table behind it in `topdown` and `wrist_right`). This is the **confirm button**.

### Required Task Sequence & Success Contract
1. Measure all three buttons using the wrist cameras (`wrist_left` for left & middle buttons, `wrist_right` for right button) from ~19 cm height (`z = 0.19` m) and `pixel_to_plane` at `z = 0.048` m.
2. Press **`left_button`** (green, card `9`) **9 times** with the **left arm**.
3. Press **`right_button`** (blue confirm, no card) **1 time** with the **right arm**.
4. Press **`middle_button`** (teal, card `1`) **1 time** with the **left arm** (and return the left arm home so it clears the table).
5. Press **`right_button`** (blue confirm, no card) **1 time** with the **right arm**.
6. Return **both arms** to their folded start (home) pose with grippers open.

---

## 2. Phase-by-Phase Execution Plan

Run each phase as a standalone short Python snippet on the real robot, inspect the printed dictionary and camera images after each phase, and proceed when the check passes.

### Phase 1: Wrist-Camera Measurement of All Three Buttons
Move the left arm above `left_button` and `middle_button`, and the right arm above `right_button` (~19 cm high, `x` offset by `-0.06` m so the wrist camera looks directly at the button cap), and compute exact 3D cap positions at `z = 0.048` m.

- **Arm**: `left` (for green and teal buttons) and `right` (for blue button)
- **Expected Step Cost**: ~140 steps
- **Script to run**:
```python
from library.skills.measure import measure_button_with_wrist

m_left = measure_button_with_wrist(
    robot, approx_xyz=[0.341, -0.011, 0.048], color_name="green", arm="left", cap_height_m=0.048
)
m_mid = measure_button_with_wrist(
    robot, approx_xyz=[0.345, -0.315, 0.048], color_name="teal", arm="left", cap_height_m=0.048
)
m_right = measure_button_with_wrist(
    robot, approx_xyz=[0.327, -0.636, 0.048], color_name="blue", arm="right", cap_height_m=0.048
)
print("MEASURED_LEFT:", m_left)
print("MEASURED_MID:", m_mid)
print("MEASURED_RIGHT:", m_right)
```
- **Check**:
  - `m_left["ok"]`, `m_mid["ok"]`, and `m_right["ok"]` are all `True` with `pixel_count >= 500`.
  - Record the measured `xyz` coordinates: `LEFT_XYZ = m_left["xyz"]`, `MID_XYZ = m_mid["xyz"]`, `RIGHT_XYZ = m_right["xyz"]`.
  - In `wrist_left`, the teal `middle_button` cap is clearly visible; in `wrist_right`, the blue `right_button` cap is clearly visible.

---

### Phase 2: Press Left Button (Green, Card '9') 9 Times + Return Left Arm Above
Move the left arm from its viewing pose back to `LEFT_XYZ`, close the gripper, and execute 9 clean vertical press-and-release strokes (`press_z = 0.036` m, `retract_z = 0.082` m, `final_z = 0.14` m).

- **Arm**: `left`
- **Expected Step Cost**: ~420 steps
- **Script to run** (substitute `LEFT_XYZ` from Phase 1):
```python
from library.skills.press import press_button_times

res_left_9 = press_button_times(
    robot,
    button_xyz=LEFT_XYZ,  # e.g. [0.341, -0.011, 0.048] from Phase 1
    count=9,
    arm="left",
    hover_z=0.11,
    press_z=0.036,
    retract_z=0.082,
    final_z=0.14,
)
print("PHASE2_LEFT_9:", res_left_9)
```
- **Check**:
  - `res_left_9["ok"] == True` and `res_left_9["completed_presses"] == 9`.
  - Every entry in `res_left_9["press_records"]` has `bottom_z <= 0.052` (confirming physical contact/depression of the cap), `top_z >= 0.068` (confirming full release between presses), and `xy_error_m <= 0.020`.
  - In `wrist_left` and `topdown`, the left gripper is closed and hovering at `z ~ 0.14` m directly over the green button.

---

### Phase 3: Press Confirm Button (Right Button, Blue) Once
Use the right arm to press the blue confirm button (`RIGHT_XYZ`) 1 time.

- **Arm**: `right`
- **Expected Step Cost**: ~80 steps
- **Script to run** (substitute `RIGHT_XYZ` from Phase 1):
```python
from library.skills.press import press_button_times

res_confirm_1 = press_button_times(
    robot,
    button_xyz=RIGHT_XYZ,  # e.g. [0.327, -0.636, 0.048] from Phase 1
    count=1,
    arm="right",
    hover_z=0.11,
    press_z=0.036,
    retract_z=0.082,
    final_z=0.14,
)
print("PHASE3_CONFIRM_1:", res_confirm_1)
```
- **Check**:
  - `res_confirm_1["ok"] == True` and `res_confirm_1["completed_presses"] == 1`.
  - `res_confirm_1["press_records"][0]["bottom_z"] <= 0.052` and `xy_error_m <= 0.020`.
  - In `wrist_right` and `topdown`, the right gripper is hovering at `z ~ 0.14` m directly above the blue button.

---

### Phase 4: Press Middle Button (Teal, Card '1') Once
Use the left arm to move at safe height (`z >= 0.14` m) to `MID_XYZ` and press the middle teal button 1 time.

- **Arm**: `left`
- **Expected Step Cost**: ~110 steps
- **Script to run** (substitute `MID_XYZ` from Phase 1):
```python
from library.skills.press import press_button_times

res_mid_1 = press_button_times(
    robot,
    button_xyz=MID_XYZ,  # e.g. [0.345, -0.315, 0.048] from Phase 1
    count=1,
    arm="left",
    hover_z=0.11,
    press_z=0.036,
    retract_z=0.082,
    final_z=0.14,
)
print("PHASE4_MID_1:", res_mid_1)
```
- **Check**:
  - `res_mid_1["ok"] == True` and `res_mid_1["completed_presses"] == 1`.
  - `res_mid_1["press_records"][0]["bottom_z"] <= 0.052` and `xy_error_m <= 0.020`.
  - In `wrist_left` and `topdown`, the left gripper is hovering at `z ~ 0.14` m directly above the middle teal button.

---

### Phase 5: Press Confirm Button (Right Button, Blue) Once + Return Both Arms Home
Use the right arm to press the blue confirm button (`RIGHT_XYZ`) 1 time, then bring both arms back to their folded home poses with grippers open.

- **Arm**: `right` (press), then `both` (home)
- **Expected Step Cost**: ~170 steps
- **Script to run** (substitute `RIGHT_XYZ` from Phase 1):
```python
from library.skills.press import press_button_times, return_arms_home

res_confirm_2 = press_button_times(
    robot,
    button_xyz=RIGHT_XYZ,  # e.g. [0.327, -0.636, 0.048] from Phase 1
    count=1,
    arm="right",
    hover_z=0.11,
    press_z=0.036,
    retract_z=0.082,
    final_z=0.14,
)
res_home = return_arms_home(robot, arm="both", safe_lift_z=0.15)
print("PHASE5_CONFIRM_2:", res_confirm_2)
print("PHASE5_HOME:", res_home)
```
- **Check**:
  - `res_confirm_2["ok"] == True` and `res_confirm_2["completed_presses"] == 1`.
  - `res_home["ok"] == True`.
  - `robot.state()` shows both arms back near `[0.254, -0.009, 0.169]` (left) and `[0.255, -0.606, 0.153]` (right) with open grippers (`gripper_opening > 0.08` m).
  - All three camera views (`topdown`, `wrist_left`, `wrist_right`) closely match the initial `t0` frames.

---

## 3. When a Check Fails: Diagnosis and Repairs

1. **Failure during Phase 1 (`m_*["ok"] == False` or `fallback_used == True`)**:
   - **Cause**: Lighting/reflection shifted the HSV values, or the button was near the edge of the wrist image.
   - **How to tell in frames**: Look at the wrist camera image from `robot.observe()`. Identify the pixel `(u, v)` of the button cap centre visually, and run `robot.pixel_to_plane("wrist_left", u, v, 0.048)` (or `"wrist_right"`).
   - **Repair cost**: ~5 steps (`robot.wait(1)` + `pixel_to_plane`).

2. **Incomplete Press Count (`completed_presses < requested_count`)**:
   - **Cause**: A stroke stopped above `z = 0.052` m (e.g. arm hit joint/reach limit or high button stiffness stopped `move_to` early) or `xy_error_m > 0.020` m.
   - **How to tell in `press_records` and frames**: Inspect each stroke's `bottom_z` and `xy_error_m`.
     - **CRITICAL WARNING ON IRREVERSIBILITY**: If `bottom_z` reached `0.040 - 0.046` m, the real button **did** physically depress even if `reached` was `False`! Do **not** blindly re-run all `count` presses, because pressing a button more times than its card shows fails the episode permanently.
     - Only execute additional presses (`count = requested_count - actual_depressed_strokes`) if a stroke clearly stayed above the cap (`bottom_z > 0.050` m) or missed the cap horizontally (`xy_error_m > 0.030` m).
   - **Repair**: Re-center `[bx, by]` from the wrist camera and call `press_button_times(..., count=missing_count, press_z=0.032, tilt=0.20)`.
   - **Repair cost**: ~55 steps per single repair press.

3. **Out of Reach (`planned: False`) on Middle Button**:
   - **Cause**: `middle_button` (`y ~ -0.315` m) is ~31.5 cm to the right of the left arm base and ~29.5 cm to the left of the right arm base. At `[0.345, -0.315]`, the distance from either base is `sqrt(0.345^2 + 0.315^2) = 0.467` m (within the 0.55 m reach for `tilt = 0.26`, but tighter if `tilt = 0`).
   - **Repair**: Keep `tilt = 0.26` (default). If the left arm reports `planned: False` for `MID_XYZ`, first move the left arm home (`robot.go_home(arm="left")`) and press `MID_XYZ` with `arm="right"` instead (since the right arm is at `y = -0.61`, only 0.295 m away in `y`).
   - **Repair cost**: ~110 steps.

---

## 4. Step Budget

Total episode budget is **2400 steps** (120 seconds at 20 Hz). Our nominal 5-phase plan uses **~920 steps (~38% of budget)**, well within the 60% target (1440 steps):

| Phase | Action | Nominal Steps | Max Allowed Steps (with repair) | Stop-Repair Cutoff (`steps_used`) |
| --- | --- | --- | --- | --- |
| Phase 1 | Wrist-cam measurement of 3 buttons | ~140 | 250 | 350 |
| Phase 2 | Press `left_button` 9 times (`left` arm) | ~420 | 600 | 1000 |
| Phase 3 | Press `right_button` 1 time (`right` arm) | ~80 | 160 | 1200 |
| Phase 4 | Press `middle_button` 1 time (`left` arm) | ~110 | 220 | 1500 |
| Phase 5 | Press `right_button` 1 time + `go_home("both")` | ~170 | 250 | 1900 |
| **Total** | **Full Episode** | **~920** | **~1480** | **Always call `return_arms_home` by step 2150** |

---

## 5. What the World Could Not Tell (Verify on Real Robot First)

1. **Exact position of `middle_button`**: At `t0`, `middle_button` was only seen full-on by `topdown` (which has 2–5 cm calibration error) and at the extreme left/right pixel borders of `wrist_left`/`wrist_right`. Check `m_mid["xyz"]` and the `wrist_left` image at the end of Phase 1 before pressing `middle_button`.
2. **Real button cap height and click travel**: Estimated cap top height is `z = 0.048` m with ~4–6 mm click travel. During Phase 2, check `res_left_9["press_records"][0]["bottom_z"]`: when `press_z = 0.036` m is commanded, the closed fingertips (`z = eef_z - 0.002` m) push the cap down to `z ~ 0.040–0.044` m. If `bottom_z` stops above `0.048` m on the real robot, lower `press_z` to `0.030` m.
3. **Arm clearance between `left` and `right` arms near the middle**: Never move both arms into the middle (`y ~ -0.31` m) at the same time. In Phase 4, the right arm stays at `y ~ -0.636` m (over the blue button) while the left arm presses the middle button at `y ~ -0.315` m, giving >30 cm lateral separation.
