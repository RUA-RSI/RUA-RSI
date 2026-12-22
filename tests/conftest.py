"""Make ``pytest tests`` work from a fresh checkout: the package root and ``scripts/`` (some tests import campaign scripts)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
