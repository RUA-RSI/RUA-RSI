"""RUA-RSI on an SE3 station through the SE3 Labs SDK (``se3labs`` 0.0.3, https://docs.se3labs.ai/docs/v0.0.3/).

The station is run by its operator from the SE3 dashboard; this machine answers as the policy through SE3's relay (no
code of ours on the station PC). One command runs one episode:

    se3labs auth login                                   # once, with the account your SE3 contact set up
    export SE3LABS_STATION=<station id> SE3LABS_ADDRESS=<relay host:port>
    python -m rua_rsi.se3.se3sdk check                  # SDK, login, and the relay's view of the station
    python -m rua_rsi.se3.se3sdk trial --handover v2/tasks/plug_charger --task recording --max-rollout-min 30 \\
        -- --backend codex --auth subscription --speed 0.5 --scale-budget

What happens:
1. The episode's task is built: ``recording`` uses the hand-over's own instruction (set the scene up as in the
   recording), a RoboDojo-Real id (``ROBODOJO-REAL-20``) samples that task with ``--seed`` (its instruction and layout).
   Either way ``--max-rollout-min`` sets the rollout limit (the registry's default is 180 s, too short for a live agent).
2. A station link (``rua_rsi.se3.station_link``) starts on this machine with ``SE3SdkIO``, which submits the job and
   waits until the operator has prepared the scene and the arms are at the start pose (all joints 0, grippers open).
3. The trial runs as with ``run_trial.sh``, with the instruction the station sent.
4. When the agent is done, the episode is ended (the station asks the operator for the score) and the session's report is
   saved in the trial folder (``se3_report.json``).

``--fake sim:<scene.xml>:<frames>[:<success.py>]`` replaces the relay and station with an in-process stand-in that speaks
the same session messages (a dry run of this whole path).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import socket
import subprocess
import sys
import time
from pathlib import Path

# hand-over task -> RoboDojo-Real task id and the recording the hand-over was made from
TASKS = {
    "press_number": ("ROBODOJO-REAL-17", "task-17"),
    "hanoi": (None, "task-34"),          # the registry's ROBODOJO-REAL-34 is now Play Stacking Toy (15 pieces, 5 pegs)
    "cover_blocks": ("ROBODOJO-REAL-13", "task-13"),
    "hang_mugs": ("ROBODOJO-REAL-05", "task-05"),
    "pack_toys": ("ROBODOJO-REAL-03", "task-03"),
    "plug_charger": ("ROBODOJO-REAL-20", "task-20"),
}
HOME_NOTE = " When you are done, let go and bring both arms back to their start pose."


def build_task(handover: Path, which: str, seed: int, minutes: float):
    from se3labs.interface.eval.task import Task_ScoreItem, Task_ScoreKind, Task_ScoreSheet, Task_Spec

    ho = json.loads((handover / "task.json").read_text())
    name = ho["task"]
    if which == "recording":
        rec = TASKS.get(name, (None, "the recording"))[1]
        return Task_Spec(
            name=f"rua_rsi_{name}",
            description=f"RUA-RSI hand-over '{name}': the scene as in SE3 recording {rec}. {ho['instruction']}",
            reset_instruction=f"Set the objects up as at the start of recording {rec}; clear the arms' reach.",
            instruction=ho["instruction"], max_rollout_time=float(minutes) * 60.0,
            scoring=Task_ScoreSheet(success=Task_ScoreItem(
                "success", f"Was the task done as instructed, with both arms back at the start pose? ({ho['instruction']})",
                Task_ScoreKind.Binary)))
    from se3labs.sdk.eval.tasks import TaskRegistry

    if which == "ROBODOJO-REAL-17":
        raise SystemExit("ROBODOJO-REAL-17 (Press By Number) needs the measured button and card layout from SE3: "
                         "TaskRegistry.get_task('ROBODOJO-REAL-17', layout=...); use --task recording until then")
    if which == "ROBODOJO-REAL-34" and name == "hanoi":
        print("[se3sdk] note: ROBODOJO-REAL-34 is Play Stacking Toy, not the three-piece stack of the hanoi hand-over; "
              "use the v3 harness for it", file=sys.stderr)
    t = TaskRegistry.get_task(which).sample_set(seed=seed, episodes=1, max_rollout_time=float(minutes) * 60.0)[0]
    return t


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def trial(a: argparse.Namespace, passthrough: list[str]) -> None:
    from .se3sdk_io import task_to_dict

    ho = Path(a.handover).resolve()
    name = json.loads((ho / "task.json").read_text())["task"]
    which = a.task if a.task != "registry" else (TASKS.get(name, (None,))[0] or "")
    if not which:
        raise SystemExit(f"no RoboDojo-Real task for hand-over {name}; pass --task <id> or --task recording")
    task = build_task(ho, which, a.seed, a.max_rollout_min)
    kind = "direct" if a.policy else ho.parent.parent.name
    out = Path(a.out or f"trials/se3_{kind}_{name}_{time.strftime('%m%d_%H%M%S')}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "se3_task.pkl").write_bytes(pickle.dumps(task))
    (out / "se3_task.json").write_text(json.dumps(task_to_dict(task), indent=1, default=str))
    live, report, key, port = out / "se3_live.json", out / "se3_report.json", out / "link.key", free_port()
    env = dict(os.environ, RUA_RSI_SE3SDK_TASK=str(out / "se3_task.pkl"), RUA_RSI_SE3SDK_LIVE=str(live),
               RUA_RSI_SE3SDK_REPORT=str(report))
    if a.fake:
        env["RUA_RSI_SE3SDK_FAKE"] = a.fake
    print(f"[se3sdk] task {task.name}: {task.instruction!r}; rollout limit {task.max_rollout_time / 60:.0f} min; trial {out}",
          flush=True)
    link_log = open(out / "se3_link.log", "w")
    link = subprocess.Popen([sys.executable, "-m", "rua_rsi.se3.station_link", "serve", "--io",
                             "station:rua_rsi.se3.se3sdk_io:SE3SdkIO", "--port", str(port), "--key-file", str(key)],
                            env=env, stdout=link_log, stderr=subprocess.STDOUT)
    try:
        t0, said = time.time(), 0.0
        while not live.exists():
            if link.poll() is not None:
                raise SystemExit(f"the station link stopped before the rollout started; see {out / 'se3_link.log'}:\n"
                                 + (out / "se3_link.log").read_text()[-2000:])
            if time.time() - said > 60:
                said = time.time()
                print(f"[se3sdk] waiting for the operator to start the episode ({int(said - t0)} s)", flush=True)
            time.sleep(1.0)
        info = json.loads(live.read_text())
        instruction = (info["task"].get("instruction") or task.instruction or "").strip()
        if which != "recording" and "start pose" not in instruction:
            instruction += HOME_NOTE
        limit_min = float(info["task"].get("max_rollout_time") or task.max_rollout_time) / 60.0
        print(f"[se3sdk] rollout live; instruction: {instruction!r}", flush=True)
        for _ in range(120):   # the link listens right after the rollout went live (it prints "serving ...")
            if "serving station:" in (out / "se3_link.log").read_text():
                break
            time.sleep(0.5)
        cmd = [sys.executable, "-m", "rua_rsi.se3.run_real", "trial", "--handover", str(ho), "--io",
               f"remote:127.0.0.1:{port}:{key}", "--out", str(out), "--instruction", instruction,
               "--minutes", f"{max(3.0, limit_min - 1.0):.1f}"] + passthrough
        if a.policy:   # a baseline: run this program once (e.g. Direct's policy.py), no live agent
            cmd[3] = "scripted"
            cmd += ["--policy", str(Path(a.policy).resolve())]
        print("[se3sdk] " + " ".join(cmd[2:5]) + " ...", flush=True)
        rc = subprocess.call(cmd, env=dict(os.environ))
        print(f"[se3sdk] trial finished (exit {rc}); ending the episode: the operator scores it on the dashboard", flush=True)
        from .station_link import RemoteIO
        try:
            r = RemoteIO("127.0.0.1", port, str(key))
            rep = r._call("end_episode", float(a.score_wait_min) * 60.0)
            r.conn.close()
        except Exception as exc:  # noqa: BLE001
            rep = {"close_reason": f"could not end the episode over the link: {exc}"}
        if not report.exists():
            report.write_text(json.dumps(rep, indent=1, default=str))
        res = rep.get("results") or []
        summary = {"state": rep.get("state"), "close_reason": rep.get("close_reason"),
                   "episodes": [{k: e.get(k) for k in ("episode_id", "end_condition", "scored", "success", "score")}
                                for e in res]}
        for k in ("ended_by", "episode_end", "relay_status"):
            if k in rep:
                summary[k] = rep[k]
        print(json.dumps(summary, indent=1, default=str))
        print(f"[se3sdk] logs: {out / 'se3_link.log'} (station session), {out / 'agent_events.jsonl'} (agent), "
              f"{out / 'workspace' / 'real' / 'log.jsonl'} (scripts), {out / 'commands.jsonl'} (joint commands), "
              f"{out / 'se3_chunks.jsonl'} (every chunk sent), {out / 'se3_obs.jsonl'} (every observation: joints, "
              f"torques, motor temperatures), {out / 'cameras.mp4'}", flush=True)
        try:
            from .inspect_trial import inspect
            (out / "inspect.txt").write_text(inspect(out) + "\n")
            print(f"[se3sdk] what was sent and how the arms moved: {out / 'inspect.txt'} "
                  f"(every command decoded: {out / 'commands_decoded.csv'})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[se3sdk] could not summarize the trial: {type(exc).__name__}: {exc}", flush=True)
    finally:
        link.terminate()
        try:
            link.wait(timeout=20)
        except subprocess.TimeoutExpired:
            link.kill()


def check(a: argparse.Namespace) -> None:
    ok = True
    try:
        import se3labs
        from se3labs.interface.wire import PROTOCOL_VERSION
        print(f"se3labs {getattr(se3labs, '__version__', '?')} (protocol {PROTOCOL_VERSION})")
    except ImportError:
        print("se3labs is not installed: pip install 'se3labs==0.0.3'"); raise SystemExit(1)
    try:
        from se3labs.sdk.auth import Client
        u = Client().user()
        print(f"login: {u.get('name')} <{u.get('email')}>, roles {[b.get('role') for b in u.get('bindings', [])]}")
    except Exception as exc:  # noqa: BLE001
        ok = False; print(f"login: {type(exc).__name__}: {exc}  (run: se3labs auth login)")
    st, ad = os.environ.get("SE3LABS_STATION"), os.environ.get("SE3LABS_ADDRESS")
    if st and ad:
        try:
            from se3labs.sdk import eval_client
            s = eval_client.get_status(st, ad)
            print(f"station {st} via {ad}: {s.state} ({len(s.episodes)}/{s.episodes_total} episodes) {s.message}")
        except Exception as exc:  # noqa: BLE001
            print(f"station {st} via {ad}: {type(exc).__name__}: {getattr(exc, 'code', lambda: '')()} {exc}"[:300])
    else:
        print("SE3LABS_STATION / SE3LABS_ADDRESS not set (ask the station operator for the station id and relay host:port)")
    for t in ("ROBODOJO-REAL-13", "ROBODOJO-REAL-20"):
        try:
            from se3labs.sdk.eval.tasks import TaskRegistry
            x = TaskRegistry.get_task(t).sample_set(seed=0, episodes=1)[0]
            print(f"{t}: {x.instruction} (default limit {x.max_rollout_time:.0f} s)")
        except Exception as exc:  # noqa: BLE001
            ok = False; print(f"{t}: {type(exc).__name__}: {exc}")
    raise SystemExit(0 if ok else 1)


def tasks(a: argparse.Namespace) -> None:
    from se3labs.sdk.eval.tasks import TaskRegistry
    for name, (tid, rec) in TASKS.items():
        line = f"{name:13s} recording {rec}  registry {tid or '-'}"
        if tid and tid != "ROBODOJO-REAL-17":
            x = TaskRegistry.get_task(tid).sample_set(seed=a.seed, episodes=1)[0]
            line += f"  e.g. (seed {a.seed}): {x.instruction}"
        print(line)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] = []
    if "--" in argv:
        i = argv.index("--"); argv, passthrough = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.se3.se3sdk")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trial", help="one episode on an SE3 station (arguments after -- go to run_real trial)")
    t.add_argument("--handover", required=True, help="v2/tasks/<task> or v3/tasks/<task>")
    t.add_argument("--task", default="recording", help="recording (the hand-over's own instruction; default), registry "
                   "(the task's RoboDojo-Real id), or an id such as ROBODOJO-REAL-20")
    t.add_argument("--seed", type=int, default=0, help="sampling seed for a RoboDojo-Real task")
    t.add_argument("--max-rollout-min", type=float, default=30.0, help="rollout limit asked of the station (minutes)")
    t.add_argument("--score-wait-min", type=float, default=15.0, help="how long to wait for the operator's score")
    t.add_argument("--out"); t.add_argument("--fake", help="sim:<scene.xml>:<frames>[:<success.py>] stand-in station (dry run)")
    t.add_argument("--policy", help="run this program's run(robot) once instead of a live agent (the Direct baseline: "
                   "python -m rua_rsi.se3.direct_real write ... then --policy <out>/workspace/policy.py)")
    sub.add_parser("check", help="SDK, login, station status")
    s = sub.add_parser("tasks", help="hand-over tasks and their RoboDojo-Real counterparts"); s.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "trial":
        if sys.platform.startswith("linux") and a.fake:
            os.environ.setdefault("MUJOCO_GL", "egl")
        trial(a, passthrough)
    else:
        {"check": check, "tasks": tasks}[a.cmd](a)


if __name__ == "__main__":
    main()
