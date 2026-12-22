"""Test sets disjoint from the development sets of benchmark v1 (written 10-19; outcome-blind, metadata only).

    python scripts/make_test_sets.py --plus-classification <LIBERO-plus>/libero/libero/benchmark/task_classification.json \
        --max-lite <LIBERO-MAX>/benchmark/lite/libero_max_lite.json

  libero_pro_test160   LIBERO-PRO: 4 suites x {lan, object} x tasks 0-9, init 0 (perturbation types not in libero_pro80)
                       + 4 suites x {swap, task} x tasks 0-9, init 1 (a new initial state of every libero_pro80 scene)
  libero_plus_test280  LIBERO-Plus: 4 suites x 7 categories x 5 easy (level <= 2) + 5 hard (level >= 4), no task and no
                       name stem in common with libero_plus112
  robocasa_test100     RoboCasa365 target tasks x 2 new episodes (seeds k + 100 and k + 150; robocasa_target100 used k, k + 50)
  libero_max100c       LIBERO-MAX Lite, 100 cases stratified as libero_max100 (seed 20261020), no case in common with
                       libero_max100 or libero_max100b
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
CATEGORIES = ["Objects Layout", "Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions",
              "Background Textures", "Sensor Noise"]
EVENTS = ["target_relocation", "receptacle_relocation", "obstacle_insertion", "camera_shift",
          "sensor_noise_onset", "illumination_switch", "visual_theme_switch", "distractor_burst"]


def stem(name: str) -> str:
    return re.split(r"_(?:view|language|initstate|light|table|noise|add|level\d|sample)\b", name)[0]


def pro_test() -> list[dict]:
    out = [{"benchmark": "libero_pro", "suite": f"{s}_{p}", "task": t, "init": 0} for s in SUITES for p in ("lan", "object")
           for t in range(10)]
    out += [{"benchmark": "libero_pro", "suite": f"{s}_{p}", "task": t, "init": 1} for s in SUITES for p in ("swap", "task")
            for t in range(10)]
    return out


def plus_test(classification: Path, dev: list[dict], per_level: int = 5) -> list[dict]:
    cls = json.loads(classification.read_text())
    out = []
    for suite in SUITES:
        by_task = {e["id"] - 1: e for e in cls[suite]}
        dev_tasks = {d["task"] for d in dev if d["suite"] == suite}
        dev_stems = {stem(by_task[t]["name"]) for t in dev_tasks}
        for cat in CATEGORIES:
            rng = random.Random(f"worldrsi-test|{suite}|{cat}")   # the project's earlier name: it seeds the draw, keep it
            used = set(dev_stems)
            for kind, lv in (("easy", (1, 2)), ("hard", (4, 5))):
                pool = sorted(t for t, e in by_task.items() if e["category"] == cat and e.get("difficulty_level") in lv
                              and t not in dev_tasks and stem(e["name"]) not in dev_stems)
                rng.shuffle(pool)
                got = []
                for t in pool:  # prefer distinct name stems, then fill
                    if stem(by_task[t]["name"]) not in used and len(got) < per_level:
                        got.append(t)
                        used.add(stem(by_task[t]["name"]))
                for t in pool:
                    if len(got) >= per_level:
                        break
                    if t not in got:
                        got.append(t)
                assert len(got) == per_level, (suite, cat, kind, len(pool))
                for t in got:
                    out.append({"benchmark": "libero_plus", "suite": suite, "task": t, "init": 0, "category": cat,
                                "level": by_task[t]["difficulty_level"], "difficulty": kind, "sample": "test",
                                "name": by_task[t]["name"]})
    return out


def robocasa_test(dev: list[dict]) -> list[dict]:
    tasks = [(d["suite"], d["task"]) for d in dev if d["seed"] < 50]
    return [{"benchmark": "robocasa", "suite": g, "task": n, "init": 2 + j, "seed": k + 100 + 50 * j, "split": "target"}
            for j in range(2) for k, (g, n) in enumerate(tasks)]


def max_test(lite: Path, excluded: set[str], n: int = 100, seed: int = 20261020) -> list[dict]:
    cases = [c for c in json.loads(lite.read_text())["cases"] if c["case_id"] not in excluded]
    rng = random.Random(seed)
    per_event = {e: n // len(EVENTS) + (1 if i < n % len(EVENTS) else 0) for i, e in enumerate(EVENTS)}
    picked = []
    for ev in EVENTS:
        k = per_event[ev]
        n_pro = round(k * 0.3)
        for source, quota in (("plus", k - n_pro), ("pro", n_pro)):
            pool = [c for c in cases if c["scenario"]["change_type"] == ev
                    and ((c.get("substrate_variant") or {}).get("benchmark") == "LIBERO-PRO") == (source == "pro")]
            by_suite = defaultdict(list)
            for c in pool:
                by_suite[c["task_suite_name"]].append(c)
            for s in by_suite.values():
                rng.shuffle(s)
            order = SUITES[:]
            rng.shuffle(order)
            got = []
            while len(got) < quota and any(by_suite[s] for s in order):
                for s in order:
                    if by_suite[s] and len(got) < quota:
                        got.append(by_suite[s].pop())
            picked += [(source, c) for c in got]
    return [{"benchmark": "libero_max", "suite": c["task_suite_name"], "task": i, "init": c["init_state_index"],
             "case_id": c["case_id"], "event": c["scenario"]["change_type"], "source": source,
             "category": c["substrate_category"], "case": c} for i, (source, c) in enumerate(picked)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plus-classification", required=True, type=Path)
    ap.add_argument("--max-lite", required=True, type=Path)
    ap.add_argument("--out", default="benchmarks/v1", type=Path)
    a = ap.parse_args()
    d = a.out
    load = lambda f: json.loads((d / f).read_text())
    sets = {
        "libero_pro_test160": pro_test(),
        "libero_plus_test280": plus_test(a.plus_classification, load("libero_plus112.json")),
        "robocasa_test100": robocasa_test(load("robocasa_target100.json")),
        "libero_max100c": max_test(a.max_lite, {c["case_id"] for f in ("libero_max100.json", "libero_max100b.json")
                                                for c in load(f)}),
    }
    dev = {(x["benchmark"], x["suite"], str(x["task"]), x["init"]) for f in ("libero_pro80.json", "libero_plus112.json")
           for x in load(f)}
    for name, lst in sets.items():
        keys = [(x["benchmark"], x["suite"], str(x["task"]), x["init"]) for x in lst]
        assert len(set(keys)) == len(keys) or name == "libero_max100c", name
        assert not (set(keys) & dev), name
        (d / f"{name}.json").write_text(json.dumps(lst, indent=1) + "\n")
        print(name, len(lst), dict(Counter(x.get("event") or x.get("category") or x["suite"] for x in lst)), file=sys.stderr)


if __name__ == "__main__":
    main()
