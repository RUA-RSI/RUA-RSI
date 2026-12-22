"""Second round of held-out sets (written 10-25; outcome-blind, metadata only), disjoint from every earlier set.

    python scripts/make_test_sets_round2.py --plus-classification <LIBERO-plus>/libero/libero/benchmark/task_classification.json \
        --max-lite <LIBERO-MAX>/benchmark/lite/libero_max_lite.json

  libero_max_lite_rest500  LIBERO-MAX Lite: the 500 cases in none of libero_max100 / 100b / 100c, so that the four
                           sets together are the whole 800-case Lite track
  libero_pro_test160b      LIBERO-PRO: 4 suites x {lan, object, swap, task} x tasks 0-9, init 2 (an initial state used by no
                           earlier set)
  libero_plus_test280b     LIBERO-Plus: 4 suites x 7 categories x 5 easy (level <= 2) + 5 hard (level >= 4; more when
                           the easy pool runs short); no task in
                           libero_plus112 or libero_plus_test280, no name stem in common with libero_plus112
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from make_test_sets import CATEGORIES, SUITES, stem


def max_rest(lite: Path, excluded: set[str]) -> list[dict]:
    out = []
    for c in json.loads(lite.read_text())["cases"]:
        if c["case_id"] in excluded:
            continue
        pro = (c.get("substrate_variant") or {}).get("benchmark") == "LIBERO-PRO"
        out.append({"benchmark": "libero_max", "suite": c["task_suite_name"], "task": len(out), "init": c["init_state_index"],
                    "case_id": c["case_id"], "event": c["scenario"]["change_type"], "source": "pro" if pro else "plus",
                    "category": c["substrate_category"], "case": c})
    return out


def pro_test_b() -> list[dict]:
    return [{"benchmark": "libero_pro", "suite": f"{s}_{p}", "task": t, "init": 2} for s in SUITES
            for p in ("lan", "object", "swap", "task") for t in range(10)]


def plus_test_b(classification: Path, dev: list[dict], earlier: list[dict], per_level: int = 5) -> list[dict]:
    cls = json.loads(classification.read_text())
    out = []
    for suite in SUITES:
        by_task = {e["id"] - 1: e for e in cls[suite]}
        dev_tasks = {d["task"] for d in dev if d["suite"] == suite}
        dev_stems = {stem(by_task[t]["name"]) for t in dev_tasks}
        taken = dev_tasks | {d["task"] for d in earlier if d["suite"] == suite}
        for cat in CATEGORIES:
            rng = random.Random(f"worldrsi-test-b|{suite}|{cat}")   # the project's earlier name: it seeds the draw, keep it
            used = set(dev_stems)
            short = 0
            for kind, lv in (("easy", (1, 2)), ("hard", (4, 5))):
                pool = sorted(t for t, e in by_task.items() if e["category"] == cat and e.get("difficulty_level") in lv
                              and t not in taken and stem(e["name"]) not in dev_stems)
                rng.shuffle(pool)
                want = per_level + short   # an easy pool that runs short is made up from the hard pool
                got = []
                for t in pool:  # prefer distinct name stems, then fill
                    if stem(by_task[t]["name"]) not in used and len(got) < want:
                        got.append(t)
                        used.add(stem(by_task[t]["name"]))
                for t in pool:
                    if len(got) >= want:
                        break
                    if t not in got:
                        got.append(t)
                for t in got:
                    out.append({"benchmark": "libero_plus", "suite": suite, "task": t, "init": 0, "category": cat,
                                "level": by_task[t]["difficulty_level"], "difficulty": kind, "sample": "test_b",
                                "name": by_task[t]["name"]})
                short = want - len(got)
                if short:
                    print(f"note: {suite} / {cat} / {kind}: {len(got)} of {want}", file=sys.stderr)
            assert short == 0, (suite, cat)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plus-classification", required=True, type=Path)
    ap.add_argument("--max-lite", required=True, type=Path)
    ap.add_argument("--out", default="benchmarks/v1", type=Path)
    a = ap.parse_args()
    d = a.out
    load = lambda f: json.loads((d / f).read_text())
    sets = {
        "libero_max_lite_rest500": max_rest(a.max_lite, {c["case_id"] for f in ("libero_max100.json", "libero_max100b.json",
                                                                               "libero_max100c.json") for c in load(f)}),
        "libero_pro_test160b": pro_test_b(),
        "libero_plus_test280b": plus_test_b(a.plus_classification, load("libero_plus112.json"), load("libero_plus_test280.json")),
    }
    key = lambda x: (x["benchmark"], x["suite"], str(x["task"]), x["init"])
    earlier = {key(x) for f in ("libero_pro80.json", "libero_plus112.json", "libero_pro_test160.json", "libero_plus_test280.json")
               for x in load(f)}
    for name, lst in sets.items():
        if name.startswith("libero_max"):
            assert len(lst) == 500 and len({x["case_id"] for x in lst}) == 500, len(lst)
        else:
            keys = [key(x) for x in lst]
            assert len(set(keys)) == len(keys) and not (set(keys) & earlier), name
        (d / f"{name}.json").write_text(json.dumps(lst, indent=1) + "\n")
        print(name, len(lst), dict(Counter(x.get("event") or x.get("category") or x["suite"] for x in lst)), file=sys.stderr)


if __name__ == "__main__":
    main()
