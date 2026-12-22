"""RUA-RSI-Continuous (rua_rsi/continual.py, the rsi_cont3 notes in rua_rsi/live.py): what passes from task to task."""

from __future__ import annotations

import json

from rua_rsi import continual, live


def _ws(tmp_path, harness="# General harness\n\nPick: close on the body.\n", skill="def f(robot):\n    return 1\n"):
    ws = tmp_path / "ws"
    (ws / "library" / "skills").mkdir(parents=True)
    (ws / "library" / "skills" / "plan_pick.py").write_text(skill)
    (ws / "library" / "lessons.md").write_text("# Lessons from earlier tasks (newest last)\n- a -> b\n")
    (ws / "general_harness.md").write_text(harness)
    (ws / "real_lessons.md").write_text("- bowl rim pinch slipped -> close on the wall lower\n")
    return ws


def test_notes_format_for_every_mode():
    for mode in continual_modes():
        stage1, live_note = live.CONT_NOTES[mode]
        text = stage1.format(k=3, first="", history="\nStage 1 of the last tasks took: task 2: 5 min, 20 tool calls, 2 dry runs.\n", soft=20)
        assert "task is number 3" in text and "{" not in text
        assert "real_lessons.md" in live_note
    assert "PHASES" in live.CONT_NOTES["rsi_cont3"][0] and "last tasks took" not in live.CONT_NOTES["rsi_cont3"][0]


def continual_modes():
    return [m for m in live.CONT_MODES]


def test_history_note_and_tool_calls(tmp_path):
    assert continual.history_note({}) == ""
    note = continual.history_note({"recent": [{"k": 4, "min": 6.4, "calls": 27, "dry_runs": 3}]})
    assert "task 4: 6 min, 27 tool calls, 3 dry runs" in note
    log = tmp_path / "ev.jsonl"
    log.write_text(json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "a", "input": {}}]}}) + "\n"
                   + json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "b", "input": {
                       "command": "./py -m rua_rsi.world.practice --policy t.py"}}]}}, separators=(",", ":")) + "\n")
    assert continual.tool_calls(log) == 2           # spaced and compact JSON
    assert continual.practice_runs(log) == 1


def test_update_state_keeps_a_good_layer_and_adds_real_lessons(tmp_path):
    prev = tmp_path / "v0"
    continual._init_state(prev, None)
    ws = _ws(tmp_path)
    out = continual.update_state(prev, tmp_path / "v1", ws, {}, 1, "put the bowl on the plate")
    assert out["kept"] and out["n_skill_files"] == 1
    assert (tmp_path / "v1" / "harness.md").read_text().startswith("# General harness")
    lessons = (tmp_path / "v1" / "library" / "lessons.md").read_text()
    assert "[real, task 1: put the bowl on the plate] bowl rim pinch slipped" in lessons
    assert json.loads((tmp_path / "v1" / "meta.json").read_text())["tasks_done"] == 1


def test_update_state_passes_the_previous_layer_on_when_unusable(tmp_path):
    prev = tmp_path / "v0"
    continual._init_state(prev, None)
    bad = _ws(tmp_path, skill="def f(:\n")
    out = continual.update_state(prev, tmp_path / "v1", bad, {}, 1, "x")
    assert not out["kept"] and "do not compile" in out["why_not_kept"]
    assert (tmp_path / "v1" / "harness.md").read_text() == continual.EMPTY_GENERAL
    big = tmp_path / "big"
    big.mkdir()
    ws2 = _ws(big, harness="x" * (continual.MAX_GENERAL_CHARS + 1))
    out2 = continual.update_state(prev, tmp_path / "v2", ws2, {}, 2, "x")
    assert not out2["kept"] and "over" in out2["why_not_kept"]
    out3 = continual.update_state(prev, tmp_path / "v3", _ws(tmp_path / "c"), {"service_error": "overloaded"}, 3, "x")
    assert not out3["kept"] and out3["why_not_kept"] == "service error in stage 1"


def test_lessons_are_capped(tmp_path):
    p = tmp_path / "lessons.md"
    p.write_text("# head\n" + "".join(f"- lesson {i}\n" for i in range(continual.MAX_LESSONS + 15)))
    assert continual._cap_lessons(p) == continual.MAX_LESSONS
    body = p.read_text().splitlines()
    assert body[0] == "# head" and body[1] == "- lesson 15"
