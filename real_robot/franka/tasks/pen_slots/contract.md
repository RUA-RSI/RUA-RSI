# Success contract: pen_slots

## Goal condition
**Task's terms.** No loose pen is left on the table. Every slot of the holder (6) holds a pen pushed into it. The
pens that were already in the holder stay in their slots, and the holder is not moved. The gripper is open and the
arm is back in its start posture.

**Measured in the world** (`success.py`; the world prefixes body names with `scene_`):
- **Pens in slots.** For each of the 6 slots (x = 0.461 + 0.0234·i, y = 0.017, shifted by the holder's actual
  offset), exactly one pen body meets all of these:
  - its centre is within 6 mm of the slot centre in x and within 2.5 cm in y;
  - its centre is below z = 0.019 (seated on the groove floor: a seated pen has its centre at 0.015, while a pen
    lying on the ribs or the rim sits higher);
  - its axis is within 10° of base y.
- **No loose pens.** No pen body is anywhere else.
- **Holder still.** The holder moved < 5 mm from where it started.
- **Gripper open.** Opening > 0.07 m.
- **Arm at home.** The arm joints are within 0.05 rad of the home pose `[0, -0.6283, 0, -2.5133, 0, 1.885, 0.7854]`.

**What the stage-2 agent sees in the real cameras:**
- **Side image.** The black tray shows 6 horizontal pens, one per row (v ≈ 147, 167, 187, 208, 229, 252 at the t0
  calibration), all level and inside the tray. No pen lies on the table (the tape strips do not count).
- **`slot_occupancy`.** `occupied` = [0, 1, 2, 3, 4, 5] and `empty` = [].
- **`locate_loose_pens`.** `n` = 0.
- **Wrist image** (from above the holder, `refine_slots_wrist`). All rows show a barrel, and no pen end sticks up.
- **`robot.state()`.** `gripper_opening_m` ≈ 0.08 and the joints are at home.

## When it must hold
At the **end of the episode**, after the final `go_home()`, with the gripper open and the arm at its start posture.

It fails for good if:
- the holder is knocked out of place, which disturbs the pens already in it;
- a pen is jammed across two slots or crushed onto another pen and cannot be removed;
- the step budget (12000) runs out before the last pen is seated and the arm is home.

## What does not count
- A script finishing without an error, or `place_pen_in_slot` returning `reached`.
- A pen *on* a slot but not pushed in: resting on a rib or the rim, slanted, or standing proud of its neighbours.
- Pens seated, but the gripper closed or the arm not at home.
- A partial result: some slots still empty, or a pen left on the table.
