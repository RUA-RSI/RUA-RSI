"""Batches: a LIBERO-MAX scene is its case, the summary counts both stages, and the analysis reads every method."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rua_rsi import batch
from rua_rsi.reality.libero_max_env import CASES_DIR, load_case

REPO = Path(__file__).resolve().parents[1]


def _spec(arm: str = "rsi", n: int = 2) -> dict:
    return {"scenario_sets": {"max": [{"file": "benchmarks/v1/libero_max100c.json", "first": n}]},
            "jobs": [{"arm": arm, "set": "max", "mode": arm, "backend": "claude"}],
            "chains": [{"name": "c", "arm": "cont", "set": "max", "backend": "claude"}]}


def test_a_libero_max_scene_keeps_its_case(tmp_path: Path) -> None:
    entries = json.loads((CASES_DIR / "libero_max100c.json").read_text())
    chain, first, second = batch.expand_jobs(_spec())
    assert [first["case_id"], second["case_id"]] == [e["case_id"] for e in entries[:2]]
    argv = batch.job_argv(first, tmp_path)
    assert argv[argv.index("--case-id") + 1] == entries[0]["case_id"]
    assert [s["case_id"] for s in chain["chain_scenarios"]] == [e["case_id"] for e in entries[:2]]


def test_load_case_checks_the_case(monkeypatch: pytest.MonkeyPatch) -> None:
    dev, held = (json.loads((CASES_DIR / f"{f}.json").read_text()) for f in ("libero_max100", "libero_max100c"))
    monkeypatch.delenv("RUA_RSI_LIBERO_MAX_CASES", raising=False)
    assert load_case(0)["case_id"] == dev[0]["case_id"]                                      # one hand-typed run: the default file
    assert load_case(0, case_id=held[0]["case_id"])["case_id"] == held[0]["case_id"]         # a scene set: the file is found by the case
    with pytest.raises(ValueError, match="in no file"):
        load_case(0, case_id="no-such-case")
    monkeypatch.setenv("RUA_RSI_LIBERO_MAX_CASES", str(CASES_DIR / "libero_max100.json"))
    with pytest.raises(ValueError, match="case mismatch"):                                   # the wrong file is an error, not another scene
        load_case(0, case_id=held[0]["case_id"])
    with pytest.raises(ValueError, match="does not exist"):
        load_case(100)
    monkeypatch.setenv("RUA_RSI_LIBERO_MAX_CASES", str(CASES_DIR / "libero_max100c.json"))
    assert load_case(0, case_id=held[0]["case_id"])["event"] == held[0]["event"]


def test_the_case_reaches_the_reality_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rua_rsi import loop
    from rua_rsi.reality import libero_max_env, server

    seen: dict = {}
    monkeypatch.setattr(loop, "server_env", lambda task: {})
    monkeypatch.setattr(loop.subprocess, "Popen", lambda cmd, **kw: seen.update(cmd=cmd) or (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):    # stop where the server process would start
        loop._start_server(loop.TaskSpec("libero_10", 0, benchmark="libero_max", case_id="the-case"), tmp_path)
    argv = seen["cmd"][seen["cmd"].index("rua_rsi.reality.server") + 1:]
    monkeypatch.setattr(libero_max_env, "LiberoMaxReality", lambda *a, **kw: seen.update(args=a, **kw))
    monkeypatch.setattr(server, "serve", lambda *a: None)
    server.main(argv)
    assert seen["args"][:2] == (0, "intervention") and seen["case_id"] == "the-case"


def test_every_libero_max_set_names_cases_that_exist() -> None:
    known = {e["case_id"]: (f.name, i) for f in CASES_DIR.glob("libero_max*.json") for i, e in enumerate(json.loads(f.read_text()))}
    assert len(known) == 800    # LIBERO-MAX Lite, each case in one file
    for f in sorted((REPO / "benchmarks" / "cont").glob("max100c_*.json")):
        for x in json.loads(f.read_text()):
            assert known[x["case_id"]] == ("libero_max100c.json", x["task"])


def _result(job_dir: Path, mode: str, **over) -> None:
    run = job_dir / "run_x"
    run.mkdir(parents=True)
    r = {"task": {"benchmark": "libero_max", "suite": "libero_goal", "task_id": 3, "init_index": 0, "seed": 0, "n_frames": 3},
         "agent": {"mode": mode, "model": "us.anthropic.claude-opus-5-5"}, "status": "live", "success": True, "success_at_end": True,
         "steps_used": 200, "info": {"instruction": "put the bowl on the plate"}, "run_dir": str(run),
         "goal_info": {"goal_state": [["on", "bowl_1", "plate_1"]]}, "goal_eval": {"target_correct": True, "destination_correct": True},
         "ground_truth_t0": {"bowl_1": [0, 0, 0], "plate_1": [0.2, 0, 0], "wine_1": [0.4, 0, 0]},
         "ground_truth_end": {"bowl_1": [0.2, 0, 0], "plate_1": [0.2, 0, 0], "wine_1": [0.4, 0, 0]},
         "timings": {"agent_s": 300.0, "total_s": 400.0}, "timeline": {"n_practice": 0},
         "agent_result": {"ok": True, "cost_usd": 1.0, "usage": {"input_tokens": 10, "output_tokens": 5}}}
    r.update(over)
    (run / "result.json").write_text(json.dumps(r))


REHEARSAL = {"timings": {"agent_s": 300.0, "evolve_s": 900.0, "total_s": 1300.0}, "world_eval": {"world_file": True, "coverage": 1.0, "mean_xy_err_m": 0.01},
             "timeline_evolve": {"n_practice": 3, "practice_success": [False, True, None], "first_world_init_s": 60.0,
                                 "compare_depth_mae_m": [0.02, 0.01]},
             "agent_result_evolve": {"ok": True, "cost_usd": 2.5, "usage": {"input_tokens": 100, "cache_read_input_tokens": 50, "output_tokens": 40}}}


def test_chain_scene_cannot_share_an_output_with_a_regular_job() -> None:
    spec = _spec()
    spec["jobs"][0]["arm"] = "cont"
    with pytest.raises(ValueError, match="unique"):
        batch.expand_jobs(spec)


def test_batch_reports_only_finished_chain_scenes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    spec = _spec()
    spec["jobs"] = [{"name": "solo", "mode": "direct", "backend": "claude"}]
    path, out = tmp_path / "spec.json", tmp_path / "out"
    path.write_text(json.dumps(spec))
    scenes = batch.expand_jobs(spec)[0]["chain_scenarios"]
    first, second = (sc["name"] for sc in scenes)
    launches: list[str] = []

    def start(cmd, **_kwargs):
        launches.append(cmd[3])
        if cmd[3] == "run":
            _result(out / "solo", "direct")
            return SimpleNamespace(poll=lambda: 0, returncode=0)
        k = launches.count("chain")
        name = scenes[k - 1]["name"]
        run = out / name / "run_x"
        live = {"ok": True, "cost_usd": k, "usage": {"input_tokens": 10 * k}}
        _result(out / name, "rsi_cont3", success=k == 1, success_at_end=k == 1, agent_result=live, **REHEARSAL)
        with (out / "_chains" / "c" / "chain.jsonl").open("a") as log:
            log.write(json.dumps({"k": k, "name": name, "run_dir": str(run), "wall_s": 1300.0 + k, "success": k == 1}) + "\n")
        # Stop after the first completed scene. Resume continues at the next one.
        rc = 1 if k == 1 else 0
        return SimpleNamespace(poll=lambda: rc, returncode=rc)

    monkeypatch.setattr(batch, "subprocess", SimpleNamespace(Popen=start, STDOUT=-2))
    monkeypatch.setattr(batch, "_gpus_full", set)
    monkeypatch.delenv("RUA_RSI_PAUSE_FILE", raising=False)
    rows = batch.run_batch(path, ["0"], out, poll_s=0)
    assert [r["name"] for r in rows] == [first, "solo"]
    assert rows[0]["returncode"] is None and rows[0]["cost_total_usd"] == 3.5
    assert batch.rebuild_report(out) == rows

    rows = batch.run_batch(path, ["1"], out, poll_s=0, resume=True)
    assert [(r["name"], r["success"], r["gpu"]) for r in rows] == [
        (first, True, "0"), (second, False, "1"), ("solo", True, "0")]
    assert [r["wall_s"] for r in rows[:2]] == [1301.0, 1302.0]
    assert [(r["cost_total_usd"], r["input_tokens"]) for r in rows[:2]] == [(3.5, 10), (4.5, 20)]
    assert rows[1]["agent_ok"] and rows[1]["rehearsed_ok"] and not rows[1]["success"]
    assert batch.run_batch(path, ["2"], out, poll_s=0, resume=True) == rows
    assert batch.rebuild_report(out) == rows
    assert launches == ["chain", "run", "chain"]
    assert json.loads((out / "summary.json").read_text()) == rows
    assert (out / "summary.md").read_text().endswith("2/3 succeeded.\n")

    # A mismatched resume must leave the original report rebuildable.
    saved = (out / "spec.yaml").read_bytes()
    spec["chains"][0]["arm"] = "different"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="unexpected scene"):
        batch.run_batch(path, ["2"], out, poll_s=0, resume=True)
    assert (out / "spec.yaml").read_bytes() == saved
    assert batch.rebuild_report(out) == rows


def test_chain_report_uses_recorded_run_unless_reconciled(tmp_path: Path) -> None:
    import os

    spec = {**_spec(), "jobs": []}
    (tmp_path / "spec.yaml").write_text(json.dumps(spec))
    first, second = (s["name"] for s in batch.expand_jobs(spec)[0]["chain_scenarios"])
    log = tmp_path / "_chains" / "c" / "chain.jsonl"
    log.parent.mkdir(parents=True)
    job = tmp_path / first
    _result(job, "rsi_cont3", success=False, success_at_end=False, **REHEARSAL)
    run = job / "run_x"
    record = {"k": 1, "name": first, "run_dir": str(run), "wall_s": 1335, "success": False,
              "cost_evolve_usd": 2.5, "cost_live_usd": 1.0}
    log.write_text(json.dumps(record) + "\n")
    # An interrupted attempt can leave files for both a retry and an unconfirmed scene.
    _result(tmp_path / second, "rsi_cont3")
    other = job / "other"
    other.mkdir()
    (other / "result.json").write_text(json.dumps({"success": True}))
    os.utime(run / "result.json", (1, 1))
    [row] = batch.rebuild_report(tmp_path)
    assert row["name"] == first and row["success"] is False and row["cost_total_usd"] == 3.5
    (run / "result.json").rename(run / "archived.json")
    [row] = batch.rebuild_report(tmp_path)
    assert row["status"] == "no_result" and row["success"] is False and row["cost_total_usd"] == 3.5

    pointer = job / "canonical_result.json"
    pointer.write_text(json.dumps({"path": "other/result.json"}))
    [row] = batch.rebuild_report(tmp_path)
    assert row["success"] is True and row["wall_s"] is None
    pointer.write_text(json.dumps({"path": "missing/result.json"}))
    with pytest.raises(ValueError, match="invalid canonical result"):
        batch.rebuild_report(tmp_path)


def test_summary_counts_the_rehearsal_and_the_live_stage(tmp_path: Path) -> None:
    _result(tmp_path / "a", "rsi", **REHEARSAL)
    _result(tmp_path / "b", "online")
    job = {"name": "a", "backend": "claude", "mode": "rsi"}
    row = batch.summarize(job, tmp_path / "a", 0, 1.0)
    assert (row["evolve_s"], row["agent_s"]) == (900.0, 300.0)
    assert (row["evolve_cost_usd"], row["cost_usd"], row["cost_total_usd"]) == (2.5, 1.0, 3.5)
    assert (row["evolve_input_tokens"], row["evolve_output_tokens"], row["input_tokens"]) == (150, 40, 10)
    assert (row["n_practice"], row["rehearsed_ok"], row["first_world_s"], row["world_depth_mae_m"]) == (3, True, 60.0, 0.01)
    online = batch.summarize({**job, "name": "b", "mode": "online"}, tmp_path / "b", 0, 1.0)
    assert online["cost_total_usd"] == online["cost_usd"] == 1.0 and online["evolve_s"] is None
    batch.write_report([row, online], tmp_path, "t")
    text = (tmp_path / "summary.md").read_text()
    head, *body = [ln for ln in text.splitlines() if ln.startswith("|")]
    assert "| stage 1 s | live s |" in head and "| total $ |" in head and "3.5" in body[1]
    assert all(ln.count("|") == head.count("|") for ln in body[:3])   # every row has every column


def test_analysis_reads_the_method_from_the_run(tmp_path: Path) -> None:
    import analyze_batch

    out = tmp_path / "heldout"
    _result(out / "max_goal_t3_opus_rsi", "rsi", **REHEARSAL)
    _result(out / "max_goal_t3_opus_online", "online", success=False, success_at_end=False,
            ground_truth_end={"bowl_1": [0, 0, 0], "plate_1": [0.2, 0, 0], "wine_1": [0.6, 0, 0]})
    _result(out / "max_goal_t3_opus_direct", "direct", status="no_policy", success=False, success_at_end=False, steps_used=2)
    rows = {r["method"]: r for r in analyze_batch.load(out)}
    assert set(rows) == {"RUA-RSI", "Online", "Direct"} and {r["model"] for r in rows.values()} == {"claude-opus-5-5"}
    assert {m: r["kind"] for m, r in rows.items()} == {"RUA-RSI": "success", "Online": "wrong_object", "Direct": "no_action"}
    assert rows["RUA-RSI"]["cost_usd"] == 3.5 and rows["RUA-RSI"]["arm"] == "opus_rsi"
    text = "\n".join(analyze_batch.report("heldout", list(rows.values())))
    assert "| RUA-RSI | claude-opus-5-5 | opus_rsi | 1 | 1/1 | 1/1 | 1/1 | 1/1 | 15.0 | 5.0 | 21.7 | 3.50 |" in text
    assert "| RUA-RSI | 1 | 0 | 0 | 0 |" in text      # the last dry run passed, and so did the real scene


def test_the_practice_robot_has_one_set_of_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("mujoco")
    from test_offline import _MINI_WORLD

    from rua_rsi import settings
    from rua_rsi.world.sim_robot import SimRobot

    for k in settings.SIM_PROFILE:
        monkeypatch.delenv(k, raising=False)
    (tmp_path / "world.xml").write_text(_MINI_WORLD)
    p = SimRobot(tmp_path / "world.xml", render=False).profile
    assert (p["gripper"], p["mass"], p["arm"]) == ("panda", "real", "compliant")
    monkeypatch.setenv("RUA_RSI_SIM_ARM", "rigid")
    assert SimRobot(tmp_path / "world.xml", render=False).profile["arm"] == "rigid"


def test_evolution_says_when_no_critic_reviews(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    from rua_rsi.meta import evolve

    for k in ("RUA_RSI_CRITIC_API_KEY", "RUA_RSI_CRITIC_API_KEY_FILE", "RUA_RSI_LOCAL_API_KEY_FILE"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit):
        evolve.main(["--out", str(tmp_path / "m"), "--train", str(tmp_path)])
    assert "--no-critic" in capsys.readouterr().err and not (tmp_path / "m").exists()
    assert [evolve.critic_status(False, []), evolve.critic_status(True, []), evolve.critic_status(True, [{"ok": True}]),
            evolve.critic_status(True, [{"ok": False}])] == ["off", "not_called", "ok", "failed"]
