"""StationIO over the SE3 Labs SDK (``se3labs`` 0.0.3): the station drives the episode through SE3's relay and this
process answers as the policy. Everything above it (``robot_real.SE3Robot``, the reality server, the live agent) is
unchanged.

The station calls ``infer`` on every observation tick. The agent's scripts call ``command`` once per 0.05 s control
step. Each command becomes a chunk whose first row is the previous target at the tick's station time and whose next rows
are the new target 0.05 s later, so the station interpolates over the step; ``command`` returns once the station clock
has passed that step (the pacing of ``se3labs.sdk.bridge.xpolicylab.SE3Env``). While the agent is thinking, ticks answer
with a hold chunk at the last target, refreshed before it runs out, so the arms hold.

One job = one episode. The constructor submits the job and returns when the rollout is live (the operator has prepared
the scene and the arms have walked to the start pose: all joints 0, grippers open). ``end_episode`` asks the station to
score the episode (``EndEpisode``) and waits for the session's report.

Configured by environment variables (set by ``python -m rua_rsi.se3.se3sdk``):
  RUA_RSI_SE3SDK_TASK      pickled ``Task_Spec`` of the episode to request
  RUA_RSI_SE3SDK_LIVE      json written when the rollout is live (the task as the station sent it, the station spec)
  RUA_RSI_SE3SDK_REPORT    json written when the session closes (state, close reason, the operator's scores)
  SE3LABS_STATION, SE3LABS_ADDRESS   station id and relay host:port, as for the ``se3labs`` CLI
  RUA_RSI_SE3SDK_FAKE      ``sim:<scene.xml>:<frames>[:<success.py>]``: an in-process stand-in station (dry run, no relay)
  RUA_RSI_SE3SDK_WAIT_S    how long to wait for the operator to start the rollout (default 7200)
  RUA_RSI_SE3SDK_LOG_DIR   where to write the session logs (default: the folder of RUA_RSI_SE3SDK_LIVE, the trial folder)

Session logs (one json object per line):
  se3_chunks.jsonl  every action chunk sent to the station: kind (command / hold), station timestamp, rate, and the rows
                    {arm: [[6 joint targets, gripper], ...]}
  se3_obs.jsonl     every observation received: station time, and per arm the joint angles, velocities, torques
                    (N*m) and motor temperatures (degC), gripper opening / torque / temperature (null where the
                    station does not report a value)
"""

from __future__ import annotations

import json
import os
import pickle
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ARMS = ("left", "right")
CAMERAS = ("topdown", "wrist_left", "wrist_right")
HOLD_S = 5.0          # an idle hold chunk reaches this far ahead and is refreshed at half that


def _vals(x: Any, nd: int = 4) -> list:
    """Floats for the logs; NaN (a value the station does not report) becomes null."""
    return [round(float(v), nd) if np.isfinite(v) else None for v in np.asarray(x, dtype=np.float64).ravel()]


def _absmax(x: Any) -> float | None:
    a = np.abs(np.asarray(x, dtype=np.float64).ravel())
    a = a[np.isfinite(a)]
    return float(a.max()) if a.size else None


def _require_sdk() -> None:
    try:
        import se3labs  # noqa: F401
        from se3labs.interface.wire import PROTOCOL_VERSION
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise RuntimeError("the SE3 Labs SDK is not installed: pip install 'se3labs==0.0.3'") from exc
    if PROTOCOL_VERSION != 4:
        print(f"[se3sdk] note: SDK protocol version {PROTOCOL_VERSION}; this adapter was written for 4 (se3labs 0.0.3)",
              flush=True)


def report_to_dict(report: Any) -> dict[str, Any]:
    from google.protobuf.json_format import MessageToDict

    return {"state": report.state, "close_reason": report.close_reason, "episodes": report.episodes, "steps": report.steps,
            "errors": list(report.errors)[-50:],
            "results": [_msg_dict(MessageToDict, r) for r in report.results]}


def _msg_dict(fn: Any, msg: Any) -> dict:
    """Keep false / zero answers (proto3 drops them by default)."""
    try:
        return fn(msg, preserving_proto_field_name=True, always_print_fields_with_no_presence=True)
    except TypeError:   # older protobuf
        return fn(msg, preserving_proto_field_name=True, including_default_value_fields=True)


def task_to_dict(task: Any) -> dict[str, Any]:
    out = {"name": task.name, "description": task.description, "reset_instruction": task.reset_instruction,
           "instruction": task.instruction, "max_rollout_time": task.max_rollout_time, "seed": task.seed,
           "success_question": task.scoring.success.prompt}
    try:
        out["parameters"] = {k: (list(v) if isinstance(v, (tuple, list)) else v) for k, v in (task.parameters or {}).items()}
        json.dumps(out["parameters"], default=str)
    except Exception:  # noqa: BLE001
        out["parameters"] = str(task.parameters)
    return out


def relay_status(timeout_s: float = 10.0) -> dict[str, Any]:
    """The relay's latest status of the station: job state, message, and the finished episodes with their end condition."""
    st, ad = os.environ.get("SE3LABS_STATION"), os.environ.get("SE3LABS_ADDRESS")
    if os.environ.get("RUA_RSI_SE3SDK_FAKE") or not st or not ad:
        return {}
    try:
        from google.protobuf.json_format import MessageToDict
        from se3labs.sdk import eval_client

        s = eval_client.get_status(st, ad, timeout_s=timeout_s)
        return {"state": s.state, "message": s.message, "episodes_total": s.episodes_total,
                "episodes": [{k: v for k, v in _msg_dict(MessageToDict, e).items() if k != "task"} for e in s.episodes]}
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", None)
        return {"error": f"{type(exc).__name__}: {code() if callable(code) else ''} {exc}"[:400]}


class SE3SdkIO:
    def __init__(self) -> None:
        _require_sdk()
        from se3labs.interface.eval.job import JobRequest
        from se3labs.interface.eval.policy import Policy

        io = self

        class _Policy(Policy):
            def initialize(self, station: Any, task: Any) -> Any:
                return io._initialize(station, task)

            def infer(self, observation: Any) -> Any:
                return io._exchange(observation)

            def reset(self) -> None:
                io._episode_over("reset by the station")

        self.cv = threading.Condition()
        self.obs: Any = None
        self.t: float | None = None           # station time of the latest observation
        self.pending: dict | None = None      # targets of the next control step
        self.until = 0.0                      # station time the current step ends
        self.last: dict | None = None         # the latest target (held while the agent thinks)
        self.hold_until = -1e18
        self.live = False
        self.ended: str | None = None
        self.end_requested = False
        self.report: Any = None
        self.error: BaseException | None = None
        self.station: Any = None
        self.task: Any = None
        self.steps = 0
        self.others: list[str] = []
        self.hold_others: dict[str, Any] = {}
        self.n_obs = self.n_chunks = self.n_holds = 0
        self.t_live_wall: float | None = None
        self.stat_wall = time.monotonic(); self.stat_obs = 0; self.stat_t: float | None = None
        self.stat_temp: dict[str, float] = {}; self.stat_tau: dict[str, float] = {}
        self.chunk_log = self.obs_log = None
        log_dir = os.environ.get("RUA_RSI_SE3SDK_LOG_DIR") or (
            str(Path(os.environ["RUA_RSI_SE3SDK_LIVE"]).parent) if os.environ.get("RUA_RSI_SE3SDK_LIVE") else "")
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self.chunk_log = open(Path(log_dir) / "se3_chunks.jsonl", "a", buffering=1)
            self.obs_log = open(Path(log_dir) / "se3_obs.jsonl", "a", buffering=1)
        task = pickle.loads(Path(os.environ["RUA_RSI_SE3SDK_TASK"]).read_bytes())
        self.request = JobRequest(tasks=(task,), policy=_Policy())
        self.thread = threading.Thread(target=self._run, name="se3sdk-session", daemon=True)
        self.thread.start()
        wait_s = float(os.environ.get("RUA_RSI_SE3SDK_WAIT_S", "7200"))
        t0, said = time.monotonic(), 0.0
        with self.cv:
            while not (self.live or self.ended or self.error):
                self.cv.wait(timeout=5.0)
                if time.monotonic() - said > 60:
                    said = time.monotonic()
                    print(f"[se3sdk] waiting for the station to start the rollout ({int(said - t0)} s); the operator "
                          "starts evaluation on the dashboard and prepares the scene", flush=True)
                if time.monotonic() - t0 > wait_s:
                    break
        if not self.live:
            raise RuntimeError(f"the rollout did not start: {self.error or self.ended or f'no rollout within {wait_s:.0f} s'}")

    # -- session thread -----------------------------------------------------------------------------------------------
    def _run(self) -> None:
        try:
            fake = os.environ.get("RUA_RSI_SE3SDK_FAKE")
            if fake:
                from .se3sdk_fake import run_fake_station
                self.report = run_fake_station(self.request, fake)
            else:
                from se3labs.sdk import eval_client
                station, address = os.environ.get("SE3LABS_STATION"), os.environ.get("SE3LABS_ADDRESS")
                if not station or not address:
                    raise RuntimeError("set SE3LABS_STATION (station id) and SE3LABS_ADDRESS (relay host:port)")
                print(f"[se3sdk] connecting to station {station} through {address}", flush=True)
                self.report = eval_client.serve_policy(station, address, self.request)
            p = os.environ.get("RUA_RSI_SE3SDK_REPORT")
            if p:
                Path(p).write_text(json.dumps(report_to_dict(self.report), indent=1, default=str))
            print(f"[se3sdk] session closed: {self.report.state} {self.report.close_reason}", flush=True)
        except BaseException as exc:  # noqa: BLE001
            self.error = exc
            print(f"[se3sdk] session error: {type(exc).__name__}: {exc}", flush=True)
        finally:
            with self.cv:
                self.ended = self.ended or "session closed"
                self.cv.notify_all()

    # -- policy callbacks (SDK stream thread; never block) -------------------------------------------------------------
    def _initialize(self, station: Any, task: Any) -> Any:
        from se3labs.interface.eval.arm import MotorizedArm_JointPose
        from se3labs.interface.eval.station import Station_JointPose

        if not set(ARMS) <= set(station.arms) or not set(CAMERAS) <= set(station.cameras):
            raise RuntimeError(f"expected a bimanual YAM station (arms {ARMS}, cameras {CAMERAS}); got arms "
                               f"{sorted(station.arms)}, cameras {sorted(station.cameras)}")
        self.others = [a for a in station.arms if a not in ARMS]   # e.g. the leader arms of a teleop station: held
        with self.cv:
            self.station, self.task = station, task
            self.obs, self.t, self.pending, self.last, self.hold_until = None, None, None, None, -1e18
            self.ended, self.end_requested, self.live = None, False, False
            self.hold_others = {}
        print(f"[se3sdk] episode initialized: {task.name}: {task.instruction!r} (rollout limit {task.max_rollout_time:.0f} s)",
              flush=True)
        # the RoboDojo-Real start pose (and the recordings' first frame): every joint at 0, grippers open
        if self.others:
            print(f"[se3sdk] station also has arms {self.others}: they get the same start pose and are held in place",
                  flush=True)
        return Station_JointPose({a: MotorizedArm_JointPose(np.zeros(spec.n_arm_dof, dtype=np.float32),
                                                            np.ones(spec.n_gripper_dof, dtype=np.float32))
                                  for a, spec in station.arms.items()})

    def _chunk(self, t: float, rows: list[dict], rate: float, kind: str = "command") -> Any:
        from se3labs.interface.eval.arm import MotorizedArm_ActionChunk
        from se3labs.interface.eval.station import Station_ActionChunk

        if self.chunk_log is not None:
            try:
                self.chunk_log.write(json.dumps({"wall": round(time.time(), 3), "t": round(float(t), 4), "kind": kind,
                                                 "rate": float(rate), "step": self.steps,
                                                 "rows": {a: [[round(float(x), 4) for x in r[a]["q"]] + [round(float(r[a]["g"]), 3)]
                                                              for r in rows] for a in ARMS}}) + "\n")
            except Exception:  # noqa: BLE001 - logging must never stop the arms
                pass

        arms = {a: MotorizedArm_ActionChunk(np.asarray([r[a]["q"] for r in rows], dtype=np.float32),
                                            np.asarray([[r[a]["g"]] for r in rows], dtype=np.float32)) for a in ARMS}
        for a, h in self.hold_others.items():   # arms that are not ours keep their first observed pose
            arms[a] = MotorizedArm_ActionChunk(np.repeat(h[0][None, :], len(rows), axis=0), np.repeat(h[1][None, :], len(rows), axis=0))
        return Station_ActionChunk(timestamp=float(t), rate=float(rate), arms=arms)

    def _exchange(self, obs: Any) -> Any:
        from se3labs.interface.eval.policy import EndEpisode

        write_live = False
        with self.cv:
            if self.end_requested:
                raise EndEpisode
            t = max(arm.timestamp for arm in obs.arms.values())
            if self.obs is None:
                write_live = True
            self.obs, self.t = obs, t
            if not self.hold_others and self.others:
                self.hold_others = {a: (np.asarray(obs.arms[a].joint_angle_q, np.float32),
                                        np.clip(np.asarray(obs.arms[a].gripper_pos, np.float32), 0.0, 1.0)) for a in self.others}
            self._tick_stats(t)
            self._log_obs(t, obs)
            if self.last is None:   # the pose the arms settled in
                self.last = {a: {"q": [float(x) for x in obs.arms[a].joint_angle_q],
                                 "g": float(np.clip(obs.arms[a].gripper_pos[0], 0.0, 1.0))} for a in ARMS}
            chunk = None
            if self.pending is not None:
                new, self.pending = self.pending, None
                dt = new.pop("_dt")
                chunk = self._chunk(t, [self.last, new, new], 1.0 / dt)   # previous target now, the new one dt later
                self.last, self.until = new, t + dt
                self.hold_until = t + HOLD_S / 2 + 1.0   # a hold chunk follows only after 1 s without commands
                self.n_chunks += 1
            elif t > self.hold_until - HOLD_S / 2:
                chunk = self._chunk(t, [self.last, self.last], 1.0 / HOLD_S, kind="hold")
                self.hold_until = t + HOLD_S
                self.n_holds += 1
            self.cv.notify_all()
        if write_live:
            self._write_live()
        return chunk

    def _log_obs(self, t: float, obs: Any) -> None:
        try:
            arms = {}
            for a in ARMS:
                o = obs.arms[a]
                arms[a] = {"q": _vals(o.joint_angle_q), "dq": _vals(o.joint_angle_vel_dq, 3), "tau": _vals(o.joint_torque, 3),
                           "temp": _vals(o.joint_temperature, 1), "g": _vals(o.gripper_pos, 3),
                           "g_tau": _vals(o.gripper_torque, 3), "g_temp": _vals(o.gripper_temperature, 1)}
                for d, x in ((self.stat_temp, list(o.joint_temperature) + list(o.gripper_temperature)), (self.stat_tau, o.joint_torque)):
                    m = _absmax(x)
                    if m is not None:
                        d[a] = max(d.get(a, m), m)
            if self.obs_log is not None:
                self.obs_log.write(json.dumps({"wall": round(time.time(), 3), "t": round(float(t), 4), "arms": arms}) + "\n")
        except Exception:  # noqa: BLE001 - logging must never stop the arms
            pass

    def _tick_stats(self, t: float) -> None:
        self.n_obs += 1; self.stat_obs += 1
        now = time.monotonic()
        if self.stat_t is None:
            self.stat_t = t
        if now - self.stat_wall >= 30.0:
            rate = self.stat_obs / (now - self.stat_wall)
            st_rate = (t - self.stat_t) / (now - self.stat_wall)
            print(f"[se3sdk] {self.n_obs} observations ({rate:.1f}/s; station clock {st_rate:.2f}x wall), "
                  f"{self.n_chunks} command chunks, {self.n_holds} hold chunks, {self.steps} commands"
                  + (f"; max motor temp " + " ".join(f"{a} {v:.0f}C" for a, v in self.stat_temp.items()) if self.stat_temp else "")
                  + (f"; max |torque| " + " ".join(f"{a} {v:.1f}Nm" for a, v in self.stat_tau.items()) if self.stat_tau else ""),
                  flush=True)
            self.stat_wall, self.stat_obs, self.stat_t = now, 0, t
            self.stat_temp, self.stat_tau = {}, {}

    def _episode_over(self, reason: str) -> None:
        with self.cv:
            first = not self.ended
            self.ended = self.ended or reason
            self.cv.notify_all()
            since = time.time() - self.t_live_wall if self.t_live_wall else None
        if first:
            print(f"[se3sdk] episode ended: {reason}" + (f", {since:.1f} s after the rollout started" if since else "")
                  + f"; {self.n_obs} observations, {self.n_chunks} command chunks, {self.steps} commands, "
                  f"end requested by us: {self.end_requested}", flush=True)
            if reason.startswith("reset") and not self.end_requested:
                threading.Thread(target=self._why, daemon=True).start()

    def _why(self) -> None:
        """The station ended the episode itself: ask the relay why (the end condition arrives with the episode result)."""
        for i in range(12):
            st = relay_status()
            print(f"[se3sdk] relay status: {json.dumps(st, default=str)[:1500]}", flush=True)
            if not st or st.get("error") or st.get("episodes"):
                return
            time.sleep(10.0)

    def _write_live(self) -> None:
        with self.cv:
            self.live = True
            self.t_live_wall = time.time()
            self.cv.notify_all()
        p = os.environ.get("RUA_RSI_SE3SDK_LIVE")
        if p:
            Path(p).write_text(json.dumps({"task": task_to_dict(self.task), "station": str(self.station),
                                           "live_unix": time.time()}, indent=1, default=str))
        print("[se3sdk] rollout live", flush=True)

    # -- StationIO ----------------------------------------------------------------------------------------------------
    def _check(self) -> None:
        if self.ended:
            raise RuntimeError(f"the episode is over ({self.ended}); the station holds or homes the arms")

    def read(self) -> dict[str, Any]:
        with self.cv:
            self._check()
            o = self.obs
        return {a: {"q": [float(x) for x in o.arms[a].joint_angle_q], "g": float(np.clip(o.arms[a].gripper_pos[0], 0.0, 1.0))}
                for a in ARMS}

    def command(self, targets: dict[str, dict[str, Any]], duration_s: float) -> None:
        new = {a: {"q": [float(x) for x in targets[a]["q"]], "g": float(np.clip(float(targets[a]["g"]), 0.0, 1.0))}
               for a in ARMS}
        new["_dt"] = float(duration_s)
        with self.cv:
            self._check()
            self.pending = new
            self.steps += 1
            ok = self.cv.wait_for(lambda: bool(self.ended) or (self.pending is None and self.t is not None
                                                                  and self.t >= self.until), timeout=max(5.0, 40 * duration_s))
            self._check()
            if not ok:
                raise RuntimeError("the station sent no observation for several seconds (link or station stalled)")

    def images(self) -> dict[str, np.ndarray]:
        with self.cv:
            self._check()
            o = self.obs
        return {c: np.ascontiguousarray(o.cameras[c].rgb[0]) for c in CAMERAS}   # D405: view 0 = the left imager

    def close(self) -> None:
        pass   # the link closing must not end the episode; end_episode does

    # -- calls the launcher makes over the station link ---------------------------------------------------------------
    def end_episode(self, wait_s: float = 3600.0) -> dict[str, Any]:
        """Ask the station to score the episode, then wait for the session to close (the operator scores it)."""
        with self.cv:
            by_station = bool(self.ended) and not self.end_requested
            if not self.ended:
                self.end_requested = True
            reason = self.ended
            self.cv.notify_all()
        t0 = time.monotonic()
        while self.thread.is_alive() and time.monotonic() - t0 < (min(wait_s, 120.0) if by_station else wait_s):
            self.thread.join(timeout=30.0)
            if self.thread.is_alive():
                print(f"[se3sdk] waiting for the session to close ({int(time.monotonic() - t0)} s): the operator scores "
                      "the episode on the dashboard", flush=True)
        if self.report is not None:
            return report_to_dict(self.report)
        out = {"state": "", "close_reason": f"no report yet ({self.error or 'session still open'})", "results": [],
               "ended_by": "station" if by_station else "policy", "episode_end": reason}
        st = relay_status()
        if st:
            out["relay_status"] = st
        return out

    def session_status(self) -> dict[str, Any]:
        with self.cv:
            return {"live": self.live, "ended": self.ended, "end_requested": self.end_requested, "station_time": self.t,
                    "commands": self.steps, "error": repr(self.error) if self.error else None,
                    "task": task_to_dict(self.task) if self.task is not None else None}
