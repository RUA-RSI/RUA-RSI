"""An in-process stand-in for an SE3 station, speaking the SDK's own session messages (``se3labs.interface.wire``).

It drives ``se3labs.sdk.eval_client.run_session`` (the code ``serve_policy`` runs over the relay) with a stream of
``ServerMsg`` built from a simulated scene (``robot_real.SimIO``, an agent-built world), so the whole path from the
policy callbacks to the live agent can be dry-run without a station: Welcome, Initialize, Observe ticks on a station clock
paced to the wall clock, the policy's chunks applied to the simulated arms, Reset, Close. The episode is "scored" by the
world's success check if one is given. Used by ``SE3SdkIO`` when ``RUA_RSI_SE3SDK_FAKE`` is set.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

TICK = 0.05           # SimIO advances in 0.05 s control steps
CAM_PERIOD = 0.2      # re-render the cameras this often (the real D405s run at 30 fps)


def _target(chunk: Any, t: float, last: dict) -> dict:
    """The chunk's target at station time t, linearly interpolated between rows (held after the last row)."""
    if chunk is None:
        return last
    x = (t - chunk.timestamp) * chunk.rate
    n = chunk.horizon
    i = int(np.clip(np.floor(x), 0, n - 1)); j = min(i + 1, n - 1); w = float(np.clip(x - i, 0.0, 1.0)) if j > i else 0.0
    out = {}
    for a, c in chunk.arms.items():
        q = (1 - w) * c.joint_angle_q[i] + w * c.joint_angle_q[j]
        g = (1 - w) * c.gripper_pos[i][0] + w * c.gripper_pos[j][0]
        out[a] = {"q": [float(v) for v in q], "g": float(g)}
    return out


def run_fake_station(request: Any, sim_spec: str) -> Any:
    from se3labs.interface.eval.arm import MotorizedArm_Observation
    from se3labs.interface.eval.camera import Camera_Observation
    import os

    from se3labs.interface.eval.repository import Bimanual_YAM_Station, Teleop_Bimanual_YAM_Station
    from se3labs.interface.eval.station import Station_Observation
    from se3labs.interface.wire import codec, pb
    from se3labs.sdk import eval_client

    from .station_reality import make_io

    teleop = os.environ.get("RUA_RSI_SE3SDK_FAKE_TELEOP") == "1"   # also two leader arms, as a teleop station reports
    spec = Teleop_Bimanual_YAM_Station if teleop else Bimanual_YAM_Station
    sim = make_io(sim_spec if sim_spec.startswith("sim:") else "sim:" + sim_spec)
    outbox = eval_client.Outbox()
    nan6, nan1 = np.full(6, np.nan, np.float32), np.full(1, np.nan, np.float32)

    def observation(t: float, imgs: dict) -> Any:
        st = sim.read()
        arms = {a: MotorizedArm_Observation(t, np.asarray(st[a]["q"], np.float32), nan6, nan6, nan6,
                                            np.asarray([np.clip(st[a]["g"], 0, 1)], np.float32), nan1, nan1, nan1)
                for a in ("left", "right")}
        for a in ("leader_left", "leader_right") if teleop else ():
            arms[a] = MotorizedArm_Observation(t, np.zeros(6, np.float32), nan6, nan6, nan6, np.ones(1, np.float32), nan1, nan1, nan1)
        cams = {c: Camera_Observation(t, np.stack([imgs[c], imgs[c]]).astype(np.uint8)) for c in imgs}
        return codec.encode_observation(Station_Observation(arms, cams), spec.cameras)

    def stream():
        hello = outbox.q.get().hello
        yield pb.ServerMsg(welcome=pb.Welcome(station=codec.encode_station_spec(spec)))
        results = []
        for k, task_msg in enumerate(hello.job.tasks):
            ep = f"ep_{k:04d}"
            yield pb.ServerMsg(initialize=pb.Initialize(episode_id=ep, task=task_msg))
            outbox.q.get()                                 # StartPose (the simulated arms already start at it)
            st = sim.read(); last = {a: {"q": st[a]["q"], "g": st[a]["g"]} for a in st}
            chunk, t, step, end, imgs, cam_t = None, 0.0, 0, "timeout", sim.images(), 0.0
            wall0 = time.monotonic()
            while t < task_msg.max_rollout_time_s:
                if t - cam_t >= CAM_PERIOD:
                    imgs, cam_t = sim.images(), t
                yield pb.ServerMsg(observe=pb.Observe(episode_id=ep, step=step, request_id=f"r{step}", deadline_s=1.0,
                                                      observation=observation(t, imgs)))
                inf = outbox.q.get().inference
                if inf.end_episode:
                    end = "policy_completed"
                    break
                if inf.HasField("chunk"):
                    chunk = codec.decode_action_chunk(inf.chunk)
                tgt = _target(chunk, t + TICK, last); last = tgt
                sim.command(tgt, TICK)
                t += TICK; step += 1
                lag = wall0 + t - time.monotonic()
                if lag > 0:
                    time.sleep(lag)
            yield pb.ServerMsg(reset=pb.Reset(episode_id=ep))
            ok = getattr(sim, "first_success_step", None) is not None
            results.append(pb.EpisodeResult(episode_id=ep, end_condition=end, scored=bool(getattr(sim, "judged", False)),
                                            success=ok, score=1.0 if ok else 0.0, task=task_msg))
        yield pb.ServerMsg(close=pb.Close(state="SUCCEEDED", reason="COMPLETED (stand-in station)", episodes=results))

    return eval_client.run_session(stream(), outbox, "fake-station", request)
