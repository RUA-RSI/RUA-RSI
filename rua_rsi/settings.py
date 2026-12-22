"""Run-wide switches read from the environment, in one place (no imports from the rest of the package).

    RUA_RSI_HARNESS     v1.6, the harness of the paper (the only one in this release)
    RUA_RSI_SIM_GRIPPER / _MASS / _ARM   the practice world's robot; by default the real robot's gripper, object masses
                         and force-limited arm (panda / real / compliant)
    RUA_RSI_SIM_TIMING  real | ideal: whether a move in the practice world costs the real robot's control steps (default real)
"""
import os

HARNESS = "v1.6"


def harness_version() -> str:
    v = os.environ.get("RUA_RSI_HARNESS")
    if v and v != HARNESS:
        raise ValueError(f"RUA_RSI_HARNESS={v}: this release has only the harness of the paper ({HARNESS})")
    return HARNESS


SIM_PROFILE = {"RUA_RSI_SIM_GRIPPER": "panda", "RUA_RSI_SIM_MASS": "real", "RUA_RSI_SIM_ARM": "compliant"}


def sim_profile() -> dict[str, str]:
    """The practice world's robot profile exported to the agent's ./py: explicit environment values win."""
    out = dict(SIM_PROFILE)
    out.update({k: os.environ[k] for k in SIM_PROFILE if os.environ.get(k)})
    return out


def sim_timing() -> str:
    return os.environ.get("RUA_RSI_SIM_TIMING") or "real"
