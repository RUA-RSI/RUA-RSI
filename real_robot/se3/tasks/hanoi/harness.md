# Stage 2: read this first

Run ONE phase at a time, inspect fresh cameras, then decide. Do not run `test_plan.py` unattended on the real robot: it is a rehearsal with approximate automatic image checks. No full physical success has been established in the simulator. Its failures produced the checks below.

## Scene, identification and goal

The tan board has FIVE pegs, not three. In the actual 640×360 overhead PNG, left to right:

|Name|Overhead (u,v)|Estimated world tip (x,y,z), metres|Evidence|
|---|---|---|---|
|D: destination|276,212|.490, -.170, .029|Shortest peg, LEFT END, nearest left arm. Left wrist tip 484,234.|
|A: auxiliary|290,210|.490, -.225, .040|Second peg. Left wrist tip 531,227.|
|S: source|305,207|.490, -.281, .041|Center peg visible through teal; left wrist 581,221; right wrist 13,206.|
|Fourth|318,208|.490, -.326, .049|Left wrist 625,215; right wrist 50,199.|
|Fifth|333,204|.490, -.380, .061|Right wrist 94,187.|

S initially holds red largest (bottom, about 50 mm wide), purple/blue middle (43 mm, rounded), teal smallest (36 mm, rounded square). Each is roughly 9 mm thick; board top roughly z=.012. Teal top roughly .039, purple .030, red .021. These are scouting estimates: widths could be off by 5–10 mm and heights by several mm. The tan mark on teal is a peg, not a digit. No readable task digits or text were established. `goal.json` lists all task objects and visibility; enlarged views are `frames/detail_*.png` and `frames/piece_detail.png`. Ignore door, cables, furniture and the table seam.

Both wrist rays place S near x=.49 but disagree by about 9 mm. The overhead calibration puts it several cm farther away. **Initial estimates are not contact targets.** Measure again from the live wrist camera. D must be distinguished from adjacent A every time.

Success: all three pieces released on D, red below purple below teal, stable, hands withdrawn. Move one piece at a time; never put a larger piece on a smaller one. D is SHORT: the final teal piece sits ABOVE its buried tip, centered on purple. A visible peg through final teal is NOT required. A reached pose or an error-free script is not success; see `contract.md`.

## Phase 0: noncontact measurement, left arm (150–300 steps)

Keep the right arm at home. Start with `robot.observe()` and `robot.state()`. Imports for subsequent short scripts:
```python
import numpy as np
from library.skills.motion import move, hover, descend_open, close_on_piece, lift, lower, release
from library.skills.measure import measure_pixel, triangulate_from_view, locate_hole_peg, refine_peg_tip, locate_color
```
Use separate calls and inspect after each:
```python
print(hover(robot, [.40,-.17], .23, 'left', yaw=1.570796, tilt=.70))
```
```python
print(move(robot, [.49,-.281,.22], 'left', yaw=1.570796, tilt=.70))
```
This puts the tool roughly 18 cm above the top piece. Large tilt is for VIEWING ONLY. Tests found the source at z=.22 reachable with tilt .70; upright or tilt .26 at that height was not reliable. A failed move can end substantially lower than requested: inspect actual pose before any follow-up. Stop if error exceeds 12 mm or planned=False; return toward the near vantage at the actual safe height, and measure from there if the higher pose is unreachable. Do not try to descend from an incomplete approach.

At the high pose observe again. Manually identify current peg-tip/hole pixels. To inspect the automatic suggestion for S:
```python
print(locate_hole_peg(robot, 'wrist_left', 'teal', piece_top_z, source_tip_z, source_guess_xyz))
```
This uses fresh RGB and exact current calibration, but its bright-wood assumption is not reliable under arbitrary lighting. Inspect the returned UV in the image; choose the cap center, not its side or the teal silhouette centroid. Tests showed the silhouette centroid was several mm biased. Manually measure each of D/A/S independently:
```python
print(measure_pixel(robot, 'wrist_left', [U,V], Z_FEATURE))
```
U,V are from the CURRENT unmoved camera; Z_FEATURE is that peg's actual tip height. Save the resulting numbers as `source_xy`, `aux_xy`, `dest_xy`, board top, peg tops, piece thicknesses and widths. Do not extrapolate peg spacing for contact. `refine_peg_tip(robot, camera, expected_xyz)` only suggests a cap pixel near an already close estimate; inspect it before using it.

Height is not known precisely from RGB. If uncertain, save the current observation's wrist calibration and a chosen feature pixel, move to a second noncontact vantage 3–5 cm away, and match the SAME physical feature:
```python
# Save prior_calib and prior_uv from robot.observe() before the view changes.
print(triangulate_from_view(robot, 'wrist_left', [U_NOW,V_NOW], prior_calib, prior_uv))
```
Require ray_gap_m < .005, parallax_rad > .06, and agreement with both images. Use the triangulated height in `measure_pixel`, then remeasure at the current view. Use visible board corners to establish board top. Cross-check all important positions with another camera; prefer the second wrist when it sees the feature. Overhead is for identity and relative arrangement, not absolute contact XY. Record calibrated parameters in a local file so separate scripts use the same confirmed values.

Before contact, retreat from the high view and restore transfer tilt at a safe location (three separate observed phases):
```python
print(move(robot, [.40,-.17,.23], 'left', yaw=1.570796, tilt=.70))
```
```python
print(move(robot, [.40,-.17,.23], 'left', yaw=1.570796, tilt=.26))
```
```python
print(move(robot, [.40,-.17,.10], 'left', yaw=1.570796, tilt=.26))
```
Check reach and actual orientation. Nominal transfer parameters: `arm='left'`, `yaw=1.570796`, `tilt=.26`, `clear_z=.10`. Upright tilt=0 repeatedly failed reach in this reconstructed geometry. Clear height must exceed every encountered peg plus held-piece bottom offset and at least 20 mm. The route only crosses D/A/S, not the tallest fifth peg. .14–.18 over S was often unreachable. Test a changed clearance/orientation EMPTY before relying on it with a held piece. Avoid the idle right arm.

## Legal transfer ledger

Write down actual stacks, bottom-to-top. The intended seven transfers are:

|Move|Piece|From → To|Source support|Destination support|After verified release|
|---|---|---|---|---|---|
|1|teal|S → D|board + red + purple|board|S=[red,purple], D=[teal]|
|2|purple|S → A|board + red|board|S=[red], A=[purple], D=[teal]|
|3|teal|D → A|board|board + purple|S=[red], A=[purple,teal], D=[]|
|4|red|S → D|board|board|S=[], A=[purple,teal], D=[red]|
|5|teal|A → S|board + purple|board|S=[teal], A=[purple], D=[red]|
|6|purple|A → D|board|board + red|S=[teal], A=[], D=[red,purple]|
|7|teal|S → D|board|board + red + purple|S=[], A=[], D=[red,purple,teal]|

For EACH row execute a–h below, inspecting between calls. Use measured values; nominal `grasp_z=source_support+.008` for a .009-thick piece, `width=piece_width+.012` (maximum .09). **Actual fingertip overlap determines a safe grasp.** Tilt makes finger corners lower than the tool. The gripper plates are 27 mm wide and 50 mm tall; the fingertips extend about 2 mm below the straight-down tool. Check the low corner clears the layer below and neighboring pegs. Do not close on the peg or on two layers.

### a. Approach (20–60 steps)
```python
print(hover(robot, source_xy, clear_z, 'left', yaw=yaw, tilt=tilt))
```
Confirm actual XY within 5 mm; remeasure if needed. Identify the expected TOP color and check the destination is empty or topped by a larger piece. Confirm the board has not shifted; if any peg moved, discard all old board coordinates and return to phase 0. No ledger update yet.

### b. Descend OPEN (25–55 steps)
```python
print(descend_open(robot, source_xy, grasp_z, width, 'left', yaw=yaw, tilt=tilt))
```
This does NOT close. Inspect both finger tips and the intended layer. Inspect actual pose after the 3-step settling wait, not just move_to's returned pose. Tested poses drifted 5–6 mm after reporting arrival. The skill reports `actual_error_m` and `yaw_error_rad`; actual yaw sometimes differed dramatically from requested yaw even with planned=True. If the actual orientation is safe, use that observed orientation for extraction; otherwise retreat and correct EMPTY. Do not rotate a gripper around an engaged peg.

For the nominal 9 mm layer, start with an approved tool-height band `[source_support+.005, source_support+.012]`; narrow it to the heights where the real fingers visibly overlap only this piece. If too high/low but still safely open and centered, one correction is:
```python
print(move(robot, [source_xy[0],source_xy[1],grasp_z], 'left', yaw=yaw, tilt=tilt, tol=.001))
```
Reinspect. At most two corrections (20–35 steps each). If still wrong, retreat and remeasure. Never compensate by forcing downward until something moves.

### c. Close only (12 steps)
```python
print(close_on_piece(robot, 'left', approved_min_tool_z, approved_max_tool_z))
```
The guard checks actual Z before closing. Check opening versus the measured piece width; nearly zero means a miss. An opening less than about 60% of expected width is a strong miss/edge-grasp warning, not possession. Confirm a single piece is bracketed and the board stayed down. Do not extract after a rejected height guard. Save actual grasp tool pose and hole position to estimate the held hole-to-tool offset.

### d. Test lift, then vertical extraction (10–25 + 15–35 steps)
First lift only 10 mm and inspect before proceeding:
```python
proof_z = min(clear_z, robot.state()['left']['eef_pos'][2] + .010)
print(lift(robot, proof_z, 'left', yaw=None, tilt=tilt))
```
Confirm the expected piece begins following, other layers and board stay down, and the opening is preserved. A binding or doubled grasp should be detected here, before full extraction. If correct, run a separate full-clearance phase:
```python
print(lift(robot, clear_z, 'left', yaw=None, tilt=tilt))
```
`yaw=None` uses the actual current yaw, reducing a commanded twist when the previous motion missed its orientation. Still inspect actual yaw afterward; the controller may change it. ONE expected piece must follow; other pieces and board must stay. Hole must clear the peg before ANY sideways move. Check grip opening has not collapsed during lift. A good opening alone is insufficient: inspect cameras.

If nothing followed or a piece fell: stop lateral motion, locate it in all cameras, open at clearance, remeasure, and retry only that piece (100–180 steps). If the board or another piece follows: lower straight back to the original support and release before revising the grasp (80–140 steps). Keep the ledger unchanged. If multiple pieces were already transported fully clear together, the one-piece-at-a-time rule has been violated; restoring them does not erase that violation. Lower safely and report rather than claiming a valid completion. A binding hole requires lowering a few mm and rechecking centering; do not pull harder or drag sideways.

### e. Carry at clearance (15–35 steps)
```python
print(hover(robot, dest_tool_xy, clear_z, 'left', yaw=None, tilt=tilt))
```
`dest_tool_xy` is destination PEG XY plus the observed tool-minus-held-hole offset, NOT automatically peg XY. Recheck this offset after any rotation/slip. A centered grip makes it close to zero; a few mm matters for peg fit. Check held piece, empty/larger destination, hole alignment, and D versus A in both views. If placement XY changed because the board moved, remeasure before lowering.

### f. Insert, keep grip (15–35 steps)
```python
print(lower(robot, dest_tool_xy, place_z+.008, 'left', yaw=None, tilt=tilt))
```
`place_z` = destination support + measured tool-to-piece-bottom vertical offset (nominal .008). When the peg protrudes above support, look for its tip entering the hole. If it is buried under the destination stack (especially final teal on D), align the held piece's center over the larger support instead. A piece perched on a peg tip, tilted, or moving the board is NOT seated.

If entry fails, lift clear, remeasure, correct 2–3 mm laterally at clearance, and try again (60–100 steps). Never sweep around while engaged. Two tries maximum before a new viewing angle. Do not open over a visibly missed peg.

### g. Seat/release (15–35 + 16 steps; separate calls)
```python
print(lower(robot, dest_tool_xy, place_z+.002, 'left', yaw=None, tilt=tilt))
```
Check level piece, correct support, and no board/finger collision. A 0–2 mm final drop is acceptable ONLY when centered and, where applicable, already threaded on the peg. Do not press the fingers into the board to force exact pose arrival. If bottom gap or offset is uncertain, inspect another view before opening.
```python
print(release(robot, width, 'left'))
```
Check the piece stays on its support. Do not release just because the controller returned reached=True.

### h. Withdraw and verify (15–35 steps)
```python
print(lift(robot, clear_z, 'left', yaw=None, tilt=tilt))
```
Observe all cameras. Piece must remain at the intended peg, level and stable, correct color/order, lower pieces unmoved, gripper empty. Compare peg positions against phase 0 for board motion. Only NOW update the ledger. In rehearsal, a script could finish several motion phases despite an earlier slip; this visual check prevents propagating that mistake.

If released on a wrong EMPTY or legally larger-topped peg, record reality and replan legal moves; do not proceed from the intended ledger. If a larger piece was put on a smaller one, the rule is already violated: stop and report. If a piece is off the board, retrieve it individually with the same measured open-descent/close/lift phases, and place on an empty or larger-topped peg. Never pick up the board to transport the stack.

## Final check and budget

After move 7, retract vertically, then toward home at clearance:
```python
print(hover(robot, [.35,-.12], .20, 'left', yaw=None, tilt=tilt))
```
```python
robot.wait(steps=20)
obs = robot.observe()
print(robot.state())
```
Confirm D has red/purple/teal bottom-to-top, all other pegs empty, hands clear, stable for at least 20 steps. Remember final teal can hide a peg that does not reach through it.

Target: 150–300 scouting + 7×200–325 transfers + final 50–80 = roughly 1,600–2,700 steps, below 3,360 (60% of 5,600). World rehearsals stopped on check failures rather than establishing a full-plan cost. Read steps_left after every phase. Reserve 350 per unfinished transfer plus 150 final. Use at most two local repairs before changing measurement/view. If remaining budget cannot cover safe completion, stop in a stable legal configuration instead of skipping checks or leaving a held piece.

## What simulation established, and what it cannot

The world includes a movable board, five pegs and three pieces with real holes, plus table and the calibrated robot/cameras. Compare images align the board and pieces approximately in both wrist views; overhead remains discrepant, consistent with its stated calibration uncertainty. Sizes, square orientations, exact peg fit, friction and lighting remain approximate. Do not tune real contact behavior from these parameters.

World tests found: high upright source poses can be unreachable; large viewing tilt permits a noncontact overhead measurement; position success does not guarantee orientation success; settling can change actual Z by several mm; a low grasp can lift the board/lower pieces; a grip may slip during extraction; a missed peg can look like a completed placement if only controller output is checked. These are reasons for the explicit checks, not claims that a particular repair always works. See `validation.md` for run results and limitations. First real priorities: confirm D identity, independently measure D/A/S and heights, then verify one-layer finger clearance and actual held-piece motion.

## Measurement and ledger repair details

If a cap detector fails or a feature is at the image edge, do not substitute the color centroid for a peg center. At the high noncontact pose, shift the view 3 cm toward the clipped feature at the same height (about 15–25 steps), observe again, and manually choose the cap/hole pixel. Check actual pose and reach after the move. For D clipped on the left, a candidate is `move(robot, [.49,-.251,.22], 'left', yaw=1.570796, tilt=.70)`. Re-measure with the NEW calibration. If that pose is unreachable, retreat to the near vantage and use two noncontact wrist views to triangulate. If the initial stack is no longer on a peg, reconstruct the actual legal state first; the initial seven-row ledger no longer applies unchanged.

Only three pegs are used in the nominal plan to keep all work on the left arm's side. Five pegs can reduce the abstract move count, but the farther pegs need separate reach and collision validation. For a legal wrong-peg recovery, this optional zero-step planner accepts only visually confirmed stacks and returns a sequence for the agent to review:
```python
from library.skills.plan import plan_stack_moves
print(plan_stack_moves(robot, actual_stacks, 'D', ['teal','purple','red']))
```
`actual_stacks` maps allowed/reachable peg names to bottom-to-top lists, with every piece appearing once. It does not locate off-board pieces, erase a prior rule violation, or authorize an untested reach. Execute any returned move through the same observed phases a–h.
