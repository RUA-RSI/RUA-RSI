"""Sample a fixed LIBERO-MAX Lite subset for RUA-RSI (benchmarks/v1/libero_max100.json).

    python scripts/sample_libero_max.py --lite <LIBERO-MAX>/benchmark/lite/libero_max_lite.json --n 100 --seed 20261018
    # held-out set for confirming changes designed on libero_max100 (no case in common):
    python scripts/sample_libero_max.py --lite ... --n 100 --seed 20261019 --exclude benchmarks/v1/libero_max100.json \
        --out benchmarks/v1/libero_max100b.json   # run with RUA_RSI_LIBERO_MAX_CASES=<that file>

Stratified over the 8 online events (100/8 per event, the remainder to the first events in a fixed order), and within an
event over source (LIBERO-Plus : LIBERO-PRO = 70 : 30, as in Lite) and task suite (round robin). Outcome-blind: only
manifest metadata is used. Each entry keeps the full frozen case so the reality server applies it exactly.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

EVENTS = ["target_relocation", "receptacle_relocation", "obstacle_insertion", "camera_shift",
          "sensor_noise_onset", "illumination_switch", "visual_theme_switch", "distractor_burst"]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]

ap = argparse.ArgumentParser()
ap.add_argument("--lite", required=True)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=20261018)
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "benchmarks/v1/libero_max100.json"))
ap.add_argument("--exclude", nargs="*", default=[], help="earlier samples (json) whose case_ids must not be drawn again")
a = ap.parse_args()

cases = json.loads(Path(a.lite).read_text())["cases"]
taken = {e["case_id"] for f in a.exclude for e in json.loads(Path(f).read_text())}
cases = [c for c in cases if c["case_id"] not in taken]
rng = random.Random(a.seed)
per_event = {e: a.n // len(EVENTS) + (1 if i < a.n % len(EVENTS) else 0) for i, e in enumerate(EVENTS)}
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
out = []
for i, (source, c) in enumerate(picked):
    out.append({"benchmark": "libero_max", "suite": c["task_suite_name"], "task": i, "init": c["init_state_index"],
                "case_id": c["case_id"], "event": c["scenario"]["change_type"], "source": source,
                "category": c["substrate_category"], "case": c})
Path(a.out).write_text(json.dumps(out, indent=1))
from collections import Counter
print(len(out), Counter(x["event"] for x in out), Counter(x["source"] for x in out), Counter(x["suite"] for x in out))
