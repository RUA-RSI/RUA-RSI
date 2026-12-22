import numpy as np


def run(robot):
    s = robot.state()
    for arm in ("right", "left"):
        p = np.array(s[arm]["eef_pos"])
        print(arm, "start", p.round(3).tolist(), "yaw", s[arm]["yaw"], "grip", s[arm]["gripper_command"], s[arm]["gripper_reading"])
        r = robot.move_to(p + np.array([0.0, 0.05, 0.05]), arm=arm)
        print(arm, "up+fwd", {k: r[k] for k in ("planned", "reached", "error_m", "steps_used")})
        print(arm, "close", robot.close_gripper(arm=arm)["state"][arm]["gripper_reading"])
        print(arm, "open", robot.open_gripper(arm=arm)["state"][arm]["gripper_reading"])
    s = robot.state()
    r = robot.move_both(np.array(s["left"]["eef_pos"]) - [0, 0, 0.04], np.array(s["right"]["eef_pos"]) - [0, 0, 0.04])
    print("both down", {k: r[k] for k in ("planned", "reached", "error_m", "steps_used")})
    print("steps", robot.state()["steps_used"], robot.state()["steps_left"])
