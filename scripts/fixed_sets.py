"""Write the fixed evaluation sets (benchmarks/v1/*.json). Run once; the files are then the reference for every run.

    python scripts/fixed_sets.py --plus-classification <LIBERO-plus>/libero/libero/benchmark/task_classification.json

Sets (one initial state per task, as in rounds 2-7):
  libero40          LIBERO: 4 suites (spatial, object, goal, 10) x tasks 0-9, init 0
  libero_pro80      LIBERO-PRO: 4 suites x {swap, task} x tasks 0-9, init 0
  libero_plus112    LIBERO-Plus: 4 suites x 7 perturbation categories x 2 easy (level <= 2) + 2 hard (level >= 4).
                    The first easy/hard pair per cell is round 3's sample (56 scenes); the second
                    pair is new, drawn with a fixed seed from the same pools, excluding round 3's tasks and tasks with the
                    same name stem.
  robocasa_target50 RoboCasa365 target tasks (18 atomic, 16 composite-seen, 16 composite-unseen), one target-kitchen
                    episode each: seed k (0-49) under split "target". Needs the RoboCasa reality backend (not yet built).

LIBERO-Plus task index t in our harness is entry id t + 1 of task_classification.json (checked by name on round 3's set).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
CATEGORIES = ["Objects Layout", "Camera Viewpoints", "Robot Initial States", "Language Instructions", "Light Conditions",
              "Background Textures", "Sensor Noise"]
ROUND3 = {  # round 3's LIBERO-Plus sample, per suite in (category order) x (easy, hard)
    "libero_spatial": [2034, 1800, 931, 971, 349, 594, 1230, 1265, 2363, 2218, 228, 87, 1514, 1595],
    "libero_object": [2052, 1901, 1001, 861, 612, 493, 1257, 1182, 2353, 2236, 219, 178, 1557, 1791],
    "libero_goal": [2268, 2212, 884, 1048, 380, 548, 1446, 1172, 2339, 2468, 84, 48, 1756, 1561],
    "libero_10": [1936, 1978, 717, 904, 537, 401, 1394, 1325, 2333, 2340, 158, 96, 1661, 1507],
}
ROBOCASA_TARGET = {
    "atomic": ["TurnOnElectricKettle", "OpenStandMixerHead", "CloseToasterOvenDoor", "OpenCabinet", "SlideDishwasherRack",
               "PickPlaceToasterToCounter", "TurnOnMicrowave", "OpenDrawer", "PickPlaceSinkToCounter",
               "PickPlaceCounterToStove", "CloseFridge", "TurnOnSinkFaucet", "PickPlaceCounterToCabinet", "CoffeeSetupMug",
               "NavigateKitchen", "PickPlaceDrawerToCounter", "TurnOffStove", "CloseBlenderLid"],
    "composite_seen": ["DeliverStraw", "GetToastedBread", "KettleBoiling", "LoadDishwasher", "PackIdenticalLunches",
                       "PreSoakPan", "PrepareCoffee", "RinseSinkBasin", "ScrubCuttingBoard", "SearingMeat",
                       "SetUpCuttingStation", "StackBowlsCabinet", "SteamInMicrowave", "StirVegetables",
                       "StoreLeftoversInBowl", "WashLettuce"],
    "composite_unseen": ["ArrangeBreadBasket", "ArrangeTea", "BreadSelection", "CategorizeCondiments", "CuttingToolSelection",
                         "GarnishPancake", "GatherTableware", "HeatKebabSandwich", "MakeIceLemonade", "PanTransfer",
                         "PortionHotDogs", "RecycleBottlesByType", "SeparateFreezerRack", "WaffleReheat",
                         "WashFruitColander", "WeighIngredients"],
}


def stem(name: str) -> str:
    """The task sentence without the perturbation suffix (view_..., _level3_sample4, _add_13, _table_1, ...)."""
    s = re.split(r"_(?:view|language|initstate|light|table|noise|add|level\d|sample)\b", name)[0]
    return s


def plus112(classification: Path) -> list[dict]:
    cls = json.loads(classification.read_text())
    out = []
    for suite in SUITES:
        by_task = {e["id"] - 1: e for e in cls[suite]}
        chosen = ROUND3[suite]
        for ci, cat in enumerate(CATEGORIES):
            old = chosen[2 * ci: 2 * ci + 2]
            for o in old:
                assert by_task[o]["category"] == cat, (suite, o, by_task[o]["category"], cat)
            used_stems = {stem(by_task[o]["name"]) for o in old}
            rng = random.Random(f"worldrsi-v1|{suite}|{cat}")   # the project's earlier name: it seeds the draw, keep it
            for kind, lv, o in (("easy", (1, 2), old[0]), ("hard", (4, 5), old[1])):
                out.append({"benchmark": "libero_plus", "suite": suite, "task": o, "init": 0, "category": cat,
                            "level": by_task[o]["difficulty_level"], "difficulty": kind, "sample": "round3",
                            "name": by_task[o]["name"]})
            for kind, lv in (("easy", (1, 2)), ("hard", (4, 5))):
                pool = sorted(t for t, e in by_task.items() if e["category"] == cat and e.get("difficulty_level") in lv
                              and t not in chosen and stem(e["name"]) not in used_stems)
                if not pool:  # fall back to any unused task of the right level
                    pool = sorted(t for t, e in by_task.items() if e["category"] == cat and e.get("difficulty_level") in lv
                                  and t not in chosen)
                t = rng.choice(pool)
                used_stems.add(stem(by_task[t]["name"]))
                out.append({"benchmark": "libero_plus", "suite": suite, "task": t, "init": 0, "category": cat,
                            "level": by_task[t]["difficulty_level"], "difficulty": kind, "sample": "v1_extra",
                            "name": by_task[t]["name"]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plus-classification", required=True, type=Path)
    ap.add_argument("--out", default="benchmarks/v1", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sets = {
        "libero40": [{"benchmark": "libero", "suite": s, "task": t, "init": 0} for s in SUITES for t in range(10)],
        "libero_pro80": [{"benchmark": "libero_pro", "suite": f"{s}_{p}", "task": t, "init": 0}
                         for s in SUITES for p in ("swap", "task") for t in range(10)],
        "libero_plus112": plus112(a.plus_classification),
        "robocasa_target50": [{"benchmark": "robocasa", "suite": grp, "task": name, "init": 0, "seed": k, "split": "target"}
                              for k, (grp, name) in enumerate((g, n) for g, ns in ROBOCASA_TARGET.items() for n in ns)],
    }
    for name, lst in sets.items():
        (a.out / f"{name}.json").write_text(json.dumps(lst, indent=1) + "\n")
        print(name, len(lst))


if __name__ == "__main__":
    main()
