"""The Franka station adapter: conventions, camera fitting, and a pick-and-place in the simulated station."""
import json
import math

import numpy as np
import pytest

from rua_rsi.franka import station


def test_euler_roundtrip_and_down_pose():
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = rng.uniform(-3, 3, 3); r[1] = rng.uniform(-1.4, 1.4)
        R = station.euler_xyz_to_R(r)
        assert np.allclose(station.euler_xyz_to_R(station.R_to_euler_xyz(R)), R, atol=1e-9)
    R = station.down_hand_R(0.3)
    assert np.allclose(R @ R.T, np.eye(3)) and abs(np.linalg.det(R) - 1) < 1e-9
    assert np.allclose(R[:, 2], [0, 0, -1]) and np.allclose(R[:, 1], [math.cos(0.3), math.sin(0.3), 0])


def test_intrinsics_scale_with_image_width():
    cfg = station.load_config()
    k = station.intrinsics(cfg, "side")
    assert (k["width"], k["height"]) == (960, 540)
    assert abs(k["fx"] - cfg["cameras"]["side"]["native"]["fx"] / 2) < 1e-6


def test_fit_pose_recovers_a_camera():
    from rua_rsi.franka.geom import fit_pose
    from rua_rsi.perception import world_to_pixel

    cfg = station.load_config()
    pos = [1.2, 0.05, 0.85]
    R = station.look_at(pos, [0.5, 0.0, 0.0], 3.0)
    c = station.calib(cfg, "side", pos, R, "test")
    xyz = [[x, y, z] for x, y, z in [(0.4, -0.2, 0.1), (0.4, 0.2, 0.15), (0.65, -0.2, 0.12), (0.65, 0.2, 0.1), (0.5, 0.0, 0.2), (0.55, 0.1, 0.05)]]
    uv = [world_to_pixel(c, p)[:2] for p in xyz]
    f = fit_pose(station.intrinsics(cfg, "side"), uv, xyz)
    assert f["rms_px"] < 0.5
    assert np.allclose(f["pos"], pos, atol=2e-3) and np.allclose(f["rot"], R, atol=2e-3)


def test_pick_and_place_in_the_simulated_station(tmp_path):
    pytest.importorskip("mujoco")
    from rua_rsi.franka.world import bowl_xml, make_world

    scene = tmp_path / "scene.xml"
    scene.write_text('<mujoco><worldbody><geom type="box" pos="0.55 0 -0.02" size="0.55 0.75 0.02"/>'
                     '<body name="cube" pos="0.5 0.05 0.0125"><freejoint/><geom type="box" size="0.0125 0.0125 0.0125" mass="0.02"/></body>'
                     + bowl_xml("bowl", 0.45, 0.3) + "</worldbody></mujoco>")
    try:
        robot, sim = make_world(scene, {"side": {"eye": [1.25, 0, 0.95], "target": [0.5, 0, 0]}}, 4000, record_every=0)
    except Exception as e:  # noqa: BLE001 - no GL here
        pytest.skip(f"simulator unavailable: {e}")
    assert robot.observe()["cameras"]["side"]["calib"]["pos"] is None     # unknown until the agent sets it
    robot.open_gripper()
    assert robot.move_to([0.5, 0.05, 0.10], yaw=0.0)["reached"]
    robot.move_to([0.5, 0.05, 0.012])
    assert robot.close_gripper()["holding_something"]
    robot.move_to([0.5, 0.05, 0.15]); robot.move_to([0.45, 0.30, 0.15]); robot.move_to([0.45, 0.30, 0.08])
    robot.open_gripper()
    x, y, z = sim.data.body("scene_cube").xpos
    assert math.hypot(x - 0.45, y - 0.30) < 0.06 and z < 0.05
    with pytest.raises(Exception):
        robot.move_to([0.5, 0.05, 0.95])           # outside the workspace: SafetyStop, nothing sent
    sim.close()


def test_yaw_change_keeps_the_last_joint_within_limits(tmp_path):
    """Turning the fingers by 90 degrees picks the hand orientation the last joint can reach."""
    pytest.importorskip("mujoco")
    from rua_rsi.franka.world import make_world

    scene = tmp_path / "scene.xml"
    scene.write_text('<mujoco><worldbody><geom type="box" pos="0.55 0 -0.02" size="0.55 0.75 0.02"/></worldbody></mujoco>')
    try:
        robot, sim = make_world(scene, {"side": {"eye": [1.25, 0, 0.95], "target": [0.5, 0, 0]}}, 4000, record_every=0)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"simulator unavailable: {e}")
    for yaw in (0.0, math.pi / 2, -math.pi / 2, 0.0, math.pi / 4, -math.pi / 3):
        r = robot.move_to([0.45, 0.0, 0.25], yaw=yaw)
        assert r.get("rejected") is None and r["reached"], (yaw, r)
        assert abs(((r["yaw"] - yaw) + math.pi / 2) % math.pi - math.pi / 2) < 0.05
    sim.close()
