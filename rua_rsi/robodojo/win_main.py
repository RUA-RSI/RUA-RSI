"""RoboDojo episodes with the RUA-RSI policy, in RoboDojo's own process on Windows (Isaac Sim needs the native driver).

Replaces RoboDojo's ``src/eval_client/main.py`` for our runs: the same config assembly, layouts, step limits and success
check, but the policy is ``XPolicyLab.policy.RUA_RSI`` called in-process, so no policy server and no port is needed.
Run with the Windows venv from the RoboDojo checkout (``<rua_rsi>\\RoboDojo``):

    <rua_rsi>\\venv\\Scripts\\python.exe -u rua_rsi_main.py --task_name stack_bowls --seed 0 --episodes 3 \\
        --run_root <rua_rsi>\\runs\\rd_direct_opus

Each episode writes ``<run_root>/<task>_L<layout>/`` (frames, ready.json, then result.json) and waits for the WSL
driver (``rua_rsi.robodojo.driver``) to drop ``go.json`` next to them.
"""

import argparse
import os
import traceback
import sys

# one GPU for Isaac (set CUDA_VISIBLE_DEVICES to choose it); must be set before Isaac is imported
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("ACCEPT_EULA", "Y")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rua_rsi_stubs"))  # h5py stub, see its docstring

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task_name", required=True)
parser.add_argument("--seed", type=int, default=0, help="RoboDojo layout set (Assets/Eval_Layout/RoboDojo/arx_x5/<seed>)")
parser.add_argument("--episodes", type=int, default=1, help="layouts to run from the set (capped by the task's eval_nums)")
parser.add_argument("--run_root", required=True)
parser.add_argument("--env_cfg_type", default="arx_x5_rua_rsi")
parser.add_argument("--wait_min", type=float, default=60.0, help="how long an episode waits for go.json")
parser.add_argument("--device_id", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True

os.environ["RUA_RSI_RD_RUN_ROOT"] = args_cli.run_root
os.environ["RUA_RSI_RD_WAIT_MIN"] = str(args_cli.wait_min)
os.environ.setdefault("ROBODOJO_ROOT", os.path.dirname(os.path.abspath(__file__)))
_root = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_root, os.path.join(_root, "XPolicyLab")]   # as scripts/eval_policy.sh sets PYTHONPATH
# RoboDojo records each episode with an `ffmpeg` subprocess; <rua_rsi>\bin holds ffmpeg.exe (imageio-ffmpeg's build)
os.environ["PATH"] = os.path.join(os.path.dirname(_root), "bin") + os.pathsep + os.environ.get("PATH", "")

from datetime import datetime

os.environ.setdefault("ROBODOJO_RUN_ID", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

from env.global_configs import BENCHMARK, ROOT_DIR  # noqa: E402
import importlib  # noqa: E402

task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # noqa: E402

add_zero_delay_kit_args(args_cli)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from omegaconf import OmegaConf  # noqa: E402

from env.global_configs import *  # noqa: E402,F401,F403
import src.eval_client.eval_env as eval_env_mod  # noqa: E402
from utils.load_file import load_yaml  # noqa: E402
from utils.pipeline_utils import *  # noqa: E402,F401,F403


class _NoPolicyServer:
    """Stands in for RoboDojo's websocket model client: our policy runs in this process."""

    def __init__(self, *a, **k):
        pass

    def call(self, func_name=None, **kw):
        return None

    def close(self):
        pass


eval_env_mod.WsModelClient = _NoPolicyServer


def main():
    task_name = args_cli.task_name
    benchmark_path = os.path.join(ROOT_DIR, "task", BENCHMARK)
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, args_cli.env_cfg_type + ".yml"))  # noqa: F405
    eval_cfg.update({"task_name": task_name, "num_envs": 1, "device_id": args_cli.device_id, "eval_batch": False,
                     "policy_name": "RUA_RSI", "additional_info": "rua_rsi_" + os.path.basename(args_cli.run_root.rstrip("\\/")), "seed": args_cli.seed,
                     "physx_monitor_enabled": False})
    deploy_cfg = {"policy_name": "RUA_RSI", "port": 0, "host": "localhost", "protocol": "ws",
                  "policy_server_url": "ws://unused", "evaluation_id": os.environ["ROBODOJO_RUN_ID"],
                  "trial_id": f"{task_name}-{os.environ['ROBODOJO_RUN_ID']}", "action_case_id": f"{task_name}_case",
                  "repeat_index": None}
    sub = lambda kind: load_yaml(os.path.join(ENV_CONFIG_PATH, kind, eval_cfg["config"][kind] + ".yml"))  # noqa: E731,F405
    env_cfg = OmegaConf.create({
        "sim": sub("sim"), "scene": sub("scene"), "camera": sub("camera"), "robot": sub("robot"),
        "task_env": load_yaml(task_registry.task_config_path(os.path.join(benchmark_path, "config"), task_name)),
        "eval_cfg": eval_cfg, "deploy_cfg": deploy_cfg,
    })
    OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
    env_cfg = process_randomization(env_cfg)  # noqa: F405
    env_cfg, eval_num = process_config(env_cfg, task_name=task_name)  # noqa: F405
    eval_num = min(int(args_cli.episodes), int(eval_num))
    eval_cfg["eval_num"] = eval_num
    OmegaConf.update(env_cfg, "eval_cfg.eval_num", eval_num, force_add=True)
    OmegaConf.update(env_cfg, "camera.default_frequency", eval_cfg["observation"].get("collect_freq", 0), force_add=True)
    env_cfg.sim.seed = [0]
    env = eval_env_mod.create_eval_env(env_cfg, simulation_app)
    env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num)
    # as RoboDojo's src/eval_client/main.py (without its PhysX monitor): advance the seed queue after every episode
    # and close the scene before the next layout, whose objects differ
    from utils.cluttered_generator import UnStableError

    attempts = 0   # an episode whose result RoboDojo cannot count (an exception) would make it try layout after layout
    while env.env_seeds is not None and attempts < eval_num + 3:
        attempts += 1
        try:
            env.reset(seed=env.env_seeds)
            env.run_eval()
        except UnStableError:
            print(f"[rua_rsi_main] unstable layout {env.env_seeds}, skipped", flush=True)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        env.seed_manager.eval_step()
        done = env.success_nums + env.fail_nums
        env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num - done) if done < eval_num else None
        if env.env_seeds is not None:
            env.close()
    print(f"[rua_rsi_main] {task_name} seed {args_cli.seed}: {env.success_nums}/{env.success_nums + env.fail_nums}")
    env.close()


if __name__ == "__main__":
    import traceback

    try:
        main()
    except BaseException:
        # Kit's close() ends the process before Python would print the traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        # Kit's telemetry transmitter can outlive this process and hold the stdout pipe open, so the WSL caller never
        # sees the exit; end it first
        try:
            import psutil

            for c in psutil.Process().children(recursive=True):
                if c.name().lower().startswith("omni.telemetry"):
                    c.kill()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        simulation_app.close()
