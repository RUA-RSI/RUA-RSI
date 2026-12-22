"""RoboDojo's arm planner for the practice world: RoboDojo's own CuroboPlanner (``rd_curobo_planner``, vendored
verbatim) built exactly as RoboDojo builds it for each ARX X5 arm (``env/robot_manager/robot_manager.py``
``_setup_planner``): planning in the arm's base frame, the table as a 3 x 3 m cuboid whose top is at 0.74 m, the
physics dt (0.004 s) as the interpolation step, RoboDojo's ``curobo.yml`` (collision spheres, self-collision, limits).

Needs the ``rua_rsi_arm`` env (torch + warp + cuRobo) and a CUDA GPU.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

X5_DIR = Path(__file__).parent
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
BASE_Z = 0.765           # env_cfg/robot/dual_x5.yml default_root_pos z (both arms)
TABLE_TOP = 0.74
SIM_DT = 0.004           # env_cfg/sim/sim_config.yml dt

_PLANNER = None


def _yml() -> Path:
    """RoboDojo's curobo.yml with its asset paths pointed at this directory."""
    src = (X5_DIR / "rd_curobo.yml").read_text()
    root = str(X5_DIR)
    src = src.replace("__X5_DIR__", root)
    d = Path(os.environ.get("RUA_RSI_X5_CACHE", tempfile.gettempdir())) / "rua_rsi_x5"
    d.mkdir(parents=True, exist_ok=True)
    out = d / "curobo.yml"
    if not out.exists() or out.read_text() != src:
        out.write_text(src)
    return out


def get_planner():
    """The one planner both arms share (RoboDojo keys its planners by robot name, and both arms are ``x5``)."""
    global _PLANNER
    if _PLANNER is None:
        from .rd_curobo_planner import CuroboPlanner

        _PLANNER = CuroboPlanner(robot_origin_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], active_joints_name=ARM_JOINTS,
                                 all_joints=ARM_JOINTS, dt=SIM_DT, yml_path=str(_yml()), table_height=TABLE_TOP - BASE_Z)
    return _PLANNER
