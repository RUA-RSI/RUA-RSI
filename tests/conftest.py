"""Make ``pytest tests`` work from a fresh checkout: the package root and ``scripts/`` on the path, and headless rendering."""
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")   # before the first import of mujoco
ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
