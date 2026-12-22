"""Prepare the agent's task workspace and render its prompt."""

from __future__ import annotations

import os
import re
import shutil
import stat
import sys
from importlib import resources
from pathlib import Path

from .. import settings

# prompts/<mode>.md: direct (a program written once), online (a live agent), rsi_evolve and rsi_real (the two stages of
# RUA-RSI), meta_real (a live agent with a frozen general harness)
MODES = ("direct", "online", "rsi_evolve", "rsi_real", "meta_real")


def harness_version() -> str:
    """RUA_RSI_HARNESS (see rua_rsi/settings.py)."""
    return settings.harness_version()


def prompt_text(name: str) -> str:
    return resources.files("rua_rsi.harness").joinpath("prompts", name).read_text()


SCENE_NOTES = {"robocasa": "scene_robocasa.md", "robodojo": "scene_robodojo.md"}  # benchmark -> extra prompt section
# benchmark -> (text in the prompts' first sentence, replacement): RoboCasa is a kitchen, RoboDojo has two arms
SCENE_INTRO = {"robocasa": ("at a table, through a small Python API", "in a kitchen, through a small Python API"),
               "robodojo": ("a robot arm (a Franka Panda with a parallel gripper) at a table",
                            "a two-arm robot (ARX X5: two 6-joint arms, each with a parallel gripper) at a table")}
# RoboCasa with the PandaOmron practice robot (practice_python): rsi_evolve's facts about the table Franka (its base
# behind the gripper, extra real steps, only the fingers replaced) and its bounded-move warning do not hold there
RC_BOUNDED = (
    "- **Bounded moves.** On the real arm a blocked `move_to` (by a fixture, a rim, the table, the object it pushes) keeps "
    "servoing until its `max_steps` (default 120), and your world's gripper is almost never blocked. Give every `move_to` "
    "a `max_steps` of about 2 × (6 + 64 × distance in m), at least 15.",
    "- **Bounded moves.** Give every `move_to` a `max_steps` of about 2 × (6 + 64 × distance in m), at least 15. A blocked "
    "`move_to` stops by itself and returns `blocked: True` (see the kitchen notes above), in your world as on the real scene.")
# skills that hold up beyond the agent's own world (11-15, RoboCasa rsi only for now)
RC_SKILLS = """- **Skills are for a scene your world only approximates.** Your world is one guess of this scene; the real one differs
  in what you could not measure (how firmly a handle can be gripped, how far and which way a fixture moves, an object's
  exact size and mass, parts you did not see). A skill that works only because your world is exactly as you built it
  will fail there. Write each skill as a closed loop: re-measure the part it acts on right before acting
  (`robot.observe()`), act in short moves, check after each move that the object or fixture itself moved as intended
  (not only the hand), and when it did not, try another way (grasp deeper, from the other side, slower) a bounded
  number of times before reporting the failure in its return value.
- **A skill is tested when it works across variations, not once.** Run it in copies of your world in which you changed
  what you only guessed. A skill that has passed in one version of your world has been tested once.
"""
RC_FACTS = """## Facts about the real robot
- **Your world's robot is the real robot** (see "Your world's robot is this robot" above): practice runs RoboCasa's own
  PandaOmron (base, torso, arm, hand and controller) at the first frame's pose. Checked against the real scene, the same
  script takes the same number of steps and the gripper ends within a millimetre. So reach, steps, a blocked move or a
  link hitting a fixture in your world are what the real robot does in the same scene. Editing the robot in `world.xml`
  has no effect.
- **What can differ is your scene.** Everything you built is an estimate: the fixtures' shapes and the parts you could
  not see (rails, lips, the inside of a cabinet or an appliance), how far and which way a door, drawer, knob or lid
  moves, where its handle is, the objects' sizes, masses and friction. A plan that passes in your world has passed in
  your guess of the scene.
- **Steps.** Recovering on the real scene from something your world did not have (a slipped handle, a blocked descent,
  a dropped object) costs steps: keep the whole plan within about 60% of the step budget in your world.
"""


# RoboCasa live stage (11-16, change live-1): the harness's caps come from an approximate world, so they must not end
# the live episode early (an Astra live agent stopped after two capped presses with 740 of 998 steps left).
RC_LIVE = ("The step counts, travel limits and attempt caps in `harness.md` come from an approximate world. If you have "
           "followed them and the cameras do not yet show the goal, do not stop: with the steps that are left, retry, go "
           "further than the harness allowed, or try another way, until the cameras show the task done or the steps run out.")


def render_prompt(mode: str, instruction: str, max_steps: int, minutes: int, benchmark: str = "libero", **extra: object) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    text = prompt_text(f"{mode}.md")
    if benchmark == "se3":  # the two-arm YAM station has its own prompts (cameras, API, world tool)
        se3 = f"{mode}_se3.md"
        if not resources.files("rua_rsi.harness").joinpath("prompts", se3).is_file():
            raise ValueError(f"mode {mode} has no SE3 prompt ({se3})")
        text = prompt_text(se3)
    if mode == "rsi_evolve" and benchmark != "se3":   # the object and appearance tools of the agent's world
        text = text.replace("## Identify the target first", prompt_text("world_tools.md") + "## Identify the target first", 1)
    if benchmark in SCENE_NOTES and benchmark != "se3":
        if benchmark in SCENE_INTRO:
            text = text.replace(*SCENE_INTRO[benchmark], 1)
        notes = prompt_text(SCENE_NOTES[benchmark])
        text = text.replace("## Identify the target first", notes + "\n## Identify the target first", 1)
        if benchmark == "robocasa" and mode == "rsi_evolve" and practice_python(benchmark):
            text = text.replace(*RC_BOUNDED, 1)
            text = text.replace("## What the skills must be\n", "## What the skills must be\n" + RC_SKILLS, 1)
            text = re.sub(r"## Facts about the real arm\n.*?(?=\n## )", lambda _: RC_FACTS.rstrip(), text, count=1, flags=re.S)
    if benchmark == "robocasa" and mode == "rsi_real":
        fin = "Do not stop while steps are left and the task is not done."
        assert fin in text
        text = text.replace(fin, fin + " " + RC_LIVE, 1)
    for key, val in {"instruction": instruction, "max_steps": max_steps, "minutes": minutes, **extra}.items():
        text = text.replace("{" + key + "}", str(val))
    return text


def practice_python(benchmark: str) -> str | None:
    """RoboCasa: the interpreter with robosuite 1.5 that runs its PandaOmron in the agent's world
    (``RUA_RSI_RC_PRACTICE_PYTHON``; see rua_rsi.world.pandaomron). None: the orchestrator's own."""
    p = os.environ.get("RUA_RSI_RC_PRACTICE_PYTHON") if benchmark == "robocasa" else None
    return p if p and os.path.exists(p) else None


def write_py_wrapper(ws: Path, benchmark: str = "libero") -> Path:
    """``./py`` runs the same interpreter as the orchestrator, with headless rendering set up.

    RoboCasa: the practice interpreter (``practice_python``), whose world robot is RoboCasa's PandaOmron."""
    py = ws / "py"
    gl = os.environ.get("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "")   # no EGL on macOS
    glline = f"export MUJOCO_GL={gl} PYOPENGL_PLATFORM={os.environ.get('PYOPENGL_PLATFORM', gl)}\n" if gl else ""
    # practice-robot profile (see SimRobot): move timing, gripper model and object masses
    profile = f"export RUA_RSI_SIM_TIMING={settings.sim_timing()}\n" + "".join(
        f"export {k}={v}\n" for k, v in settings.sim_profile().items())
    # the rua_rsi helpers this orchestrator runs (a second checkout run with PYTHONPATH, not only the installed one)
    pkg_parent = Path(__file__).resolve().parents[2]
    harness = f"export RUA_RSI_HARNESS={harness_version()}\n"
    python = sys.executable
    if practice_python(benchmark):
        python = practice_python(benchmark)
        harness += "export RUA_RSI_SIM_ROBOT=pandaomron NUMBA_CACHE_DIR=/tmp/numba_cache\n"

    py.write_text(
        "#!/usr/bin/env bash\n"
        f"{glline}"
        # numpy's BLAS otherwise starts one thread per core in every practice process (dozens run at once)
        "export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}\n"
        f'export PYTHONPATH="{pkg_parent}${{PYTHONPATH:+:$PYTHONPATH}}"\n'
        + harness + profile
        + f'exec "{python}" "$@"\n'
    )
    py.chmod(py.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return py


def first_frame_images(ws: Path) -> list[Path]:
    """The first frame of every camera the environment has (``frames/<camera>_t0.png``), for backends that take images
    with the prompt. RUA-RSI's only input from a new scene is these first frames (all cameras), their depth if the
    environment has it, their calibration and the robot state; the agent reads the rest from ``frames/`` itself."""
    return sorted((ws / "frames").glob("*_t0.png"))


def prepare_workspace(ws: Path, library_src: Path | None, benchmark: str = "libero") -> None:
    ws.mkdir(parents=True, exist_ok=True)
    api = prompt_text("robot_api_se3.md" if benchmark == "se3" else "robot_api.md")
    if benchmark in SCENE_NOTES and benchmark != "se3":
        api += "\n" + prompt_text(SCENE_NOTES[benchmark])
    (ws / "robot_api.md").write_text(api)
    write_py_wrapper(ws, benchmark=benchmark)
    lib_dst = ws / "library"
    if library_src and library_src.exists():
        shutil.copytree(library_src, lib_dst, dirs_exist_ok=True)
    else:
        lib_dst.mkdir(exist_ok=True)
