import argparse
import importlib
import logging

import gymnasium as gym
from agxPythonModules.utils.callbacks import KeyboardCallback as kc
import agxSDK

from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
import agxcave.agxtasks  # noqa: F401


logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)

parser = argparse.ArgumentParser(description="AGX Cave scripted controller runner")
parser.add_argument("--task", required=True, help="AGX task name")
parser.add_argument("--num_episodes", type=int, default=1, help="Number of episodes")
parser.add_argument("--headless", action="store_true", default=False, help="Run in headless mode")
parser.add_argument(
    "--render-interval",
    type=int,
    default=1,
    help="How many simulation steps to do between renderings, 1 = every timestep, 0 = never",
)
parser.add_argument("--sequence_path", type=str, default=None, help="Optional YAML sequence path override")
parser.add_argument("agx_args", nargs=argparse.REMAINDER, help="Additional AGX arguments")

args = parser.parse_args()

cfg = parse_env_cfg(args.task, device="cpu", headless=args.headless, render_interval=args.render_interval)

task_spec = gym.spec(args.task)
scripted_entry_point = task_spec.kwargs.get("scripted_control_cfg_entry_point")
if not scripted_entry_point:
    raise RuntimeError(f"No scripted control config for task: {args.task}")

scripted_module = importlib.import_module(scripted_entry_point)
if not hasattr(scripted_module, "create_env_cfg_with_scripted_control"):
    raise RuntimeError("Scripted control module missing create_env_cfg_with_scripted_control")

cfg = scripted_module.create_env_cfg_with_scripted_control(cfg, args.sequence_path)
logger.info("Scripted control enabled")

env = gym.make(args.task, cfg=cfg, agx_args=args.agx_args)
should_close = False


def _on_close(evt):
    global should_close
    if evt.down:
        should_close = True


if getattr(env.unwrapped, "app", None) is not None:
    kc.bind(
        name="scripted_agent_close",
        key=agxSDK.GuiEventListener.KEY_Escape,
        mode=kc.Mode.NATIVE,
        callback=_on_close,
    )

for episode in range(args.num_episodes):
    logger.info("Episode %d/%d", episode + 1, args.num_episodes)
    obs, info = env.reset()

    step_count = 0
    total_reward = 0.0
    done = False

    while not done and not should_close:
        obs, reward, terminated, truncated, info = env.step(None)
        done = terminated or truncated
        step_count += 1
        total_reward += float(reward)

    if should_close:
        logger.info("Escape pressed, closing scripted control session")
        break

    logger.info("Episode complete: %d steps, reward: %.2f", step_count, total_reward)

logger.info("Scripted control session complete")
env.close()
