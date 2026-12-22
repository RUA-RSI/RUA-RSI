"""One line per job of a batch directory (status, success, agent time, errors).

    python scripts/batch_status.py runs/batch_matrix_object_1014_0414
"""

from __future__ import annotations

import sys
from pathlib import Path

from rua_rsi.batch import latest_result, needs_rerun


def main() -> None:
    out = Path(sys.argv[1])
    for d in sorted(p for p in out.iterdir() if p.is_dir() and not p.name.startswith("_")):
        r = latest_result(d)
        if r is None:
            print(f"{d.name:22s} running")
            continue
        ar, t = r.get("agent_result") or {}, r.get("timings") or {}
        err = (ar.get("error") or "")[:70]
        print(f"{d.name:22s} {str(r.get('status')):10s} succ={str(r.get('success')):5s} agent_ok={str(ar.get('ok')):5s} "
              f"rc={ar.get('returncode')} agent_s={t.get('agent_s')} wait_s={t.get('agent_backoff_s')} total_s={t.get('total_s')} "
              f"rerun={needs_rerun(d)} err={err!r}")


if __name__ == "__main__":
    main()
