"""Dry-run policy executing the exact phases of harness.md using library/skills."""

from library.skills.measure import measure_button_with_wrist
from library.skills.press import press_button_times, return_arms_home


def run(robot):
    # Phase 1: Wrist-camera measurement of all three buttons
    m_left = measure_button_with_wrist(
        robot,
        approx_xyz=[0.341, -0.011, 0.048],
        color_name="green",
        arm="left",
        cap_height_m=0.048,
    )
    m_mid = measure_button_with_wrist(
        robot,
        approx_xyz=[0.345, -0.315, 0.048],
        color_name="teal",
        arm="left",
        cap_height_m=0.048,
    )
    m_right = measure_button_with_wrist(
        robot,
        approx_xyz=[0.327, -0.636, 0.048],
        color_name="blue",
        arm="right",
        cap_height_m=0.048,
    )
    print("MEASURED_LEFT:", m_left)
    print("MEASURED_MID:", m_mid)
    print("MEASURED_RIGHT:", m_right)

    left_xyz = m_left["xyz"]
    mid_xyz = m_mid["xyz"]
    right_xyz = m_right["xyz"]

    # Phase 2: Press left button (green, card '9') 9 times with left arm
    res_left_9 = press_button_times(
        robot,
        button_xyz=left_xyz,
        count=9,
        arm="left",
        hover_z=0.11,
        press_z=0.036,
        retract_z=0.082,
        final_z=0.14,
    )
    print("PHASE2_LEFT_9:", res_left_9)

    # Phase 3: Press confirm button (right button, blue, no card) once with right arm
    res_confirm_1 = press_button_times(
        robot,
        button_xyz=right_xyz,
        count=1,
        arm="right",
        hover_z=0.11,
        press_z=0.036,
        retract_z=0.082,
        final_z=0.14,
    )
    print("PHASE3_CONFIRM_1:", res_confirm_1)

    # Phase 4: Press middle button (teal, card '1') once with left arm
    res_mid_1 = press_button_times(
        robot,
        button_xyz=mid_xyz,
        count=1,
        arm="left",
        hover_z=0.11,
        press_z=0.036,
        retract_z=0.082,
        final_z=0.14,
    )
    print("PHASE4_MID_1:", res_mid_1)

    # Phase 5: Press confirm button (right button, blue, no card) once with right arm, then return both arms home
    res_confirm_2 = press_button_times(
        robot,
        button_xyz=right_xyz,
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
