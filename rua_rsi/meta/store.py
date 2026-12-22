"""The meta-harness store: every evaluated harness version with its code, scores and full episode records.

    store/v<k>/harness.md                 the procedure the live agent reads first
    store/v<k>/library/skills/*.py        the functions it imports
    store/v<k>/CHANGES.md                 what this version changed and why (written by the proposer)
    store/v<k>/meta.json                  parent version, proposer run, validation
    store/v<k>/score.json                 {"n", "success", "rate", "episodes": [{task, seed, success, steps_used, ...}]}
    store/v<k>/eval/<task>_s<seed>/       result.json, prompt.md, agent_events.jsonl, final.md, notes.md, goal.json,
                                          real/ (scripts, their log, the camera frames after each script)

    ./py -m rua_rsi.meta.store list                 versions, parents, scores
    ./py -m rua_rsi.meta.store show v3              CHANGES.md and the episode table of v3
    ./py -m rua_rsi.meta.store episodes v3 --failed
    ./py -m rua_rsi.meta.store diff v1 v3           harness.md and skills, unified diff
"""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
from typing import Any


def versions(store: Path) -> list[Path]:
    vs = [p for p in store.glob("v*") if p.is_dir() and p.name[1:].isdigit()]
    return sorted(vs, key=lambda p: int(p.name[1:]))


def score(v: Path) -> dict[str, Any]:
    p = v / "score.json"
    return json.loads(p.read_text()) if p.exists() else {}


def best(store: Path) -> Path | None:
    """Highest success rate among evaluated versions; ties go to the later version."""
    scored = [(score(v).get("rate", -1), int(v.name[1:]), v) for v in versions(store) if score(v)]
    return max(scored)[2] if scored else None


def _files(v: Path) -> dict[str, str]:
    out = {"harness.md": (v / "harness.md").read_text(errors="ignore") if (v / "harness.md").exists() else ""}
    for f in sorted((v / "library" / "skills").glob("**/*.py")) if (v / "library" / "skills").is_dir() else []:
        out[str(f.relative_to(v))] = f.read_text(errors="ignore")
    return out


def cmd_list(store: Path) -> None:
    b = best(store)
    print(f"{'version':8s} {'parent':7s} {'success':>9s} {'rate':>6s}  harness  skills  note")
    for v in versions(store):
        s, m = score(v), json.loads((v / "meta.json").read_text()) if (v / "meta.json").exists() else {}
        f = _files(v)
        rate = f"{s['rate']:.2f}" if "rate" in s else "  -"
        print(f"{v.name:8s} {str(m.get('parent', '-')):7s} {str(s.get('success', '-')) + '/' + str(s.get('n', '-')):>9s} {rate:>6s}"
              f"  {len(f['harness.md']):6d}c  {len(f) - 1:5d}   {'best' if b == v else ''} {m.get('note', '')}")


def cmd_episodes(store: Path, name: str, failed: bool) -> None:
    v = store / name
    for e in score(v).get("episodes", []):
        if failed and e.get("success"):
            continue
        print(f"{'OK ' if e.get('success') else 'x  '} {e['task']:32s} s{e['seed']}  steps {e.get('steps_used')}/{e.get('budget')}"
              f"  scripts {e.get('real_steps')}  {e.get('status')}  {v.name}/eval/{e['task']}_s{e['seed']}/")


def cmd_show(store: Path, name: str) -> None:
    v = store / name
    print((v / "CHANGES.md").read_text(errors="ignore") if (v / "CHANGES.md").exists() else "(no CHANGES.md)")
    s = score(v)
    print(f"\nscore: {s.get('success')}/{s.get('n')}")
    cmd_episodes(store, name, False)


def cmd_diff(store: Path, a: str, b: str) -> None:
    fa, fb = _files(store / a), _files(store / b)
    for k in sorted(set(fa) | set(fb)):
        d = difflib.unified_diff(fa.get(k, "").splitlines(), fb.get(k, "").splitlines(), f"{a}/{k}", f"{b}/{k}", lineterm="")
        txt = "\n".join(d)
        if txt:
            print(txt)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.meta.store")
    ap.add_argument("--store", default="store")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    s = sub.add_parser("show"); s.add_argument("version")
    e = sub.add_parser("episodes"); e.add_argument("version"); e.add_argument("--failed", action="store_true")
    d = sub.add_parser("diff"); d.add_argument("a"); d.add_argument("b")
    a = ap.parse_args(argv)
    st = Path(a.store)
    if a.cmd == "list":
        cmd_list(st)
    elif a.cmd == "show":
        cmd_show(st, a.version)
    elif a.cmd == "episodes":
        cmd_episodes(st, a.version, a.failed)
    else:
        cmd_diff(st, a.a, a.b)


if __name__ == "__main__":
    main()
