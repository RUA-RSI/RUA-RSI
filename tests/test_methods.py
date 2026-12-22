"""The four methods and the environment-agnostic input (no simulator, no credentials)."""
from pathlib import Path

from rua_rsi.backends.codex_cli import CodexBackend
from rua_rsi.harness.workspace import first_frame_images
from rua_rsi import live

ROOT = Path(__file__).resolve().parents[1]


def test_codex_default_is_astra():
    assert CodexBackend(auth="subscription").model == "gpt-6-astra"
    assert CodexBackend(auth="bedrock").model == "openai.gpt-6-astra"
    assert CodexBackend(auth="bedrock", model="gpt-6.1-sol").model == "gpt-6.1-sol"


def test_meta_rsi_is_a_live_rsi_mode_with_the_paper_meta_harness():
    assert "meta_rsi" in live.LIVE_MODES and set(live.RSI_MODES) == {"rsi", "meta_rsi"}
    meta = ROOT / live.DEFAULT_META_HARNESS
    assert (meta / "harness.md").is_file() and (meta / "library" / "skills").is_dir()


def test_first_frames_of_every_camera(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    for name in ("wrist_t0.png", "agentview_t0.png", "wrist_left_t0.png", "agentview_t1.png", "agentview_t0_calib.json"):
        (frames / name).write_bytes(b"x")
    assert [p.name for p in first_frame_images(tmp_path)] == ["agentview_t0.png", "wrist_left_t0.png", "wrist_t0.png"]


def test_capture_frames_writes_a_stage1_task_dir(tmp_path):
    """capture_frames records what stage 1 reads: every camera's first frames, their calibration, the state, task.json."""
    import json
    import shutil

    import numpy as np
    import pytest

    src = ROOT / "real_robot/se3/tasks/press_number/frames"
    if not src.is_dir():
        pytest.skip("needs the recorded SE3 start state")
    pytest.importorskip("mujoco")
    from rua_rsi.se3.capture_frames import capture
    from rua_rsi.se3.world import top_from_calib

    io_dir = tmp_path / "io"; io_dir.mkdir()
    for name in ("topdown_t0_calib.json", "state_t0.json"):
        shutil.copy(src / name, io_dir / name)
    (io_dir / "scene.xml").write_text('<mujoco><worldbody><geom type="box" pos="0.4 -0.3 -0.04" size="0.6 0.7 0.02"/></worldbody></mujoco>')
    out = tmp_path / "task"
    try:
        meta = capture(f"sim:{io_dir / 'scene.xml'}:{io_dir}", out, "demo", "Press 3.", 1200, n_frames=2, gap_s=0)
    except Exception as e:  # no GL in this environment
        pytest.skip(f"rendering unavailable: {e}")
    assert meta["cameras"] == ["topdown", "wrist_left", "wrist_right"]
    assert json.loads((out / "task.json").read_text())["max_steps"] == 1200
    for cam in meta["cameras"]:
        for k in (0, 1):
            assert (out / "frames" / f"{cam}_t{k}.png").exists() and (out / "frames" / f"{cam}_t{k}_calib.json").exists()
    assert not list((out / "frames").glob("*_depth.npy"))
    asset = json.loads((ROOT / "rua_rsi/se3/assets/top_calib.json").read_text())
    back = top_from_calib(out / "frames" / "topdown_t0_calib.json")
    q1, q2 = np.array(asset["quat_wxyz_optical"]), np.array(back["quat_wxyz_optical"])
    assert min(abs(q1 - q2).max(), abs(q1 + q2).max()) < 1e-9 and back["pos"] == asset["pos"]
