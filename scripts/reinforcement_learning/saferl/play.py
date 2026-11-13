"""Evaluate a trained Safe-RL agent in AGX Cave environments."""

import argparse
import os
import sys
import time
from typing import TYPE_CHECKING, cast
import torch
import numpy as np
import gymnasium as gym
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from agxcave.agxenvs.utils.dict import replace_strings_with_slices
from agxcave.agxenvs.utils.hydra_utils import _rehydrate_enum_values, hydra_overrides_to_config, hydra_task_config
from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.agxrl.saferl.vecenv_wrapper import SubprocSafeRlWrapper
import agxcave.agxtasks  # noqa: F401 - task registration

if TYPE_CHECKING:
    from safe_rl.modules import SACActorCritic

AGENT_ENTRY_POINTS = {
    "ppo": "saferl_cfg_entry_point",
    "p3o": "saferl_p3o_cfg_entry_point",
    "sac": "saferl_sac_cfg_entry_point",
}


def add_play_args(parser):
    parser.add_argument("--task", type=str, required=True, help="Name of the task.")
    parser.add_argument(
        "--algorithm",
        type=str,
        default="ppo",
        choices=["ppo", "p3o", "sac"],
        help="Algorithm used during training (default: ppo)",
    )
    parser.add_argument(
        "--load-run",
        type=str,
        required=True,
        help="Run directory or timestamp (e.g., 2026-03-02_23-02-27)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Model iteration (e.g., 5000). Uses latest if not provided.",
    )
    parser.add_argument("--num-episodes", type=int, default=10, help="Number of episodes to evaluate")
    parser.add_argument("--device", type=str, default=None, help="Inference device (default: from agent config)")
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use deterministic policy. Disable with --no-deterministic.",
    )
    parser.add_argument("--video", action="store_true", default=False, help="Record video")
    parser.add_argument("--headless", action="store_true", help="Run without viewer")
    parser.add_argument("agx_args", nargs=argparse.REMAINDER, help="Additional AGX arguments")


def get_task_and_clean_args():
    """Strip custom CLI args before Hydra sees sys.argv."""
    task_name = None
    original_argv = sys.argv.copy()
    cleaned_argv = [sys.argv[0]]

    i = 1
    while i < len(original_argv):
        arg = original_argv[i]
        if arg == "--task" and i + 1 < len(original_argv):
            task_name = original_argv[i + 1]
            i += 2
        elif arg in ["--deterministic", "--no-deterministic", "--video", "--headless"]:
            i += 1
        elif arg in ["--load-run", "--checkpoint", "--num-episodes", "--device", "--algorithm"]:
            i += 2 if i + 1 < len(original_argv) else 1
        else:
            cleaned_argv.append(arg)
            i += 1

    sys.argv = cleaned_argv
    return task_name, original_argv


def find_latest_model(run_dir):
    """Return (filename, iteration) for the highest-numbered model_*.pt in run_dir."""
    candidates = [
        (int(f.replace("model_", "").replace(".pt", "")), f)
        for f in os.listdir(run_dir)
        if f.startswith("model_") and f.endswith(".pt") and f.replace("model_", "").replace(".pt", "").isdigit()
    ]
    if not candidates:
        raise FileNotFoundError(f"No model files found in {run_dir}")
    candidates.sort(reverse=True)
    return candidates[0][1], candidates[0][0]


class PolicyObsWrapper(gym.ObservationWrapper):
    """Extract the 'policy' key from a dict observation space."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = cast(gym.spaces.Dict, env.observation_space)["policy"]

    def observation(self, observation):
        obs = observation["policy"]
        if torch.is_tensor(obs):
            obs = obs.squeeze(0)
        return obs


def make_env(task: str, env_cfg, agx_args: list[str]):
    def _init():
        render_mode = None if env_cfg.sim.headless else "human"
        env = gym.make(task, cfg=env_cfg, render_mode=render_mode, agx_args=agx_args)
        env = PolicyObsWrapper(env)
        return env

    return _init


parser = argparse.ArgumentParser(description="Evaluate trained Safe-RL agent.")
add_play_args(parser)
_, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])
task_name: str = args_cli.task

AGENT = AGENT_ENTRY_POINTS[args_cli.algorithm]


@hydra_task_config(task_name, AGENT)
def main(env_cfg, agent_cfg):
    """Load a checkpoint and run evaluation episodes."""
    candidates = [
        os.path.join("logs", "saferl", task_name, args_cli.algorithm, args_cli.load_run),
        os.path.join("logs", "saferl", args_cli.load_run),
        args_cli.load_run,
    ]
    run_dir = next((c for c in candidates if os.path.isdir(c)), None)
    if run_dir is None:
        raise FileNotFoundError("Run directory not found. Tried:\n  " + "\n  ".join(candidates))

    if args_cli.checkpoint is None:
        model_file, model_iter = find_latest_model(run_dir)
        print(f"Using latest model: {model_file} (iteration {model_iter})")
    else:
        model_file = f"model_{args_cli.checkpoint}.pt"

    model_path = os.path.join(run_dir, model_file)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    env_cfg.play_mode()
    # Hydra has already applied user overrides; restore their precedence over the profile.
    env_overrides = []
    for override in HydraConfig.get().overrides.task:
        # Hydra has already handled add/force-add; reapply the resulting value.
        override = override.lstrip("+")
        if override.startswith("env."):
            env_overrides.append(override.removeprefix("env."))
    if env_overrides:
        overrides = cast(dict, OmegaConf.to_container(hydra_overrides_to_config(env_overrides), resolve=True))
        env_cfg.from_dict(_rehydrate_enum_values(replace_strings_with_slices(overrides), env_cfg))
    env_cfg.sim.headless = args_cli.headless

    agx_args = list(args_cli.agx_args) if args_cli.agx_args else []
    video_path: str | None = None
    if args_cli.video:
        video_dir = os.path.join(run_dir, "video")
        os.makedirs(video_dir, exist_ok=True)
        video_path = os.path.join(video_dir, f"eval_{int(time.time())}")
        if "--captureVideo" not in agx_args:
            agx_args.extend(["--captureVideo", "1"])
        if "--videoName" not in agx_args:
            agx_args.extend(["--videoName", video_path])

    env = SubprocSafeRlWrapper(
        [make_env(task_name, env_cfg, agx_args)],
        cfg=env_cfg,
        clip_actions=getattr(agent_cfg, "clip_actions", None),
        use_subproc=False,
    )

    num_obs = env.num_obs
    num_actions = env.num_actions
    device = args_cli.device if args_cli.device is not None else agent_cfg.device

    loaded = torch.load(model_path, map_location=device, weights_only=False)

    policy_cfg = agent_cfg.to_dict()["policy"]
    policy_class_name = policy_cfg.pop("class_name", "ActorCritic")

    if args_cli.algorithm == "sac":
        from safe_rl.modules import SACActorCritic

        policy = SACActorCritic(num_obs, num_obs, num_actions, **policy_cfg).to(device)
    elif policy_class_name == "ActorCriticCost":
        # TODO: Switch out ActorCriticCost, safe_rl.modules does not contain it. Leave these errors until then.
        from safe_rl.modules import ActorCriticCost

        num_costs = len(env.cost_limits) if env.cost_limits else 1
        policy = ActorCriticCost(num_obs, num_obs, num_actions, num_costs=num_costs, **policy_cfg).to(device)
    else:
        from safe_rl.modules import ActorCritic

        policy = ActorCritic(num_obs, num_obs, num_actions, **policy_cfg).to(device)

    policy.load_state_dict(loaded["model_state_dict"])
    policy.eval()

    obs_normalizer = torch.nn.Identity()
    if getattr(agent_cfg, "empirical_normalization", False) and "obs_norm_state_dict" in loaded:
        from safe_rl.modules import EmpiricalNormalization

        obs_normalizer = EmpiricalNormalization(shape=[num_obs]).to(device)
        obs_normalizer.load_state_dict(loaded["obs_norm_state_dict"])
        obs_normalizer.eval()

    print(
        f"[eval] model={model_path}  algo={args_cli.algorithm.upper()}  device={device}"
        f"  episodes={args_cli.num_episodes}  deterministic={args_cli.deterministic}"
    )

    episode_rewards, episode_lengths = [], []

    for episode in range(args_cli.num_episodes):
        print(f"Episode {episode + 1}/{args_cli.num_episodes}")

        obs, _ = env.reset()
        obs = obs.to(device)

        episode_reward, episode_length, done = 0.0, 0, False

        while not done:
            with torch.no_grad():
                normalized_obs = obs_normalizer(obs)
                if args_cli.deterministic:
                    action = policy.act_inference(normalized_obs)
                elif args_cli.algorithm == "sac":
                    action = cast("SACActorCritic", policy).act(normalized_obs, deterministic=False)
                else:
                    action = policy.act(normalized_obs)

            try:
                obs, reward, dones, info = env.step(action)
            except ExitException as e:
                print(e)
                break

            if not torch.is_tensor(obs):
                obs = torch.tensor(obs, dtype=torch.float32)
            obs = obs.to(device)

            done = bool(dones[0].item()) if torch.is_tensor(dones) else bool(dones[0])
            step_reward = float(reward[0].item()) if torch.is_tensor(reward) else float(reward[0])
            episode_reward += step_reward
            episode_length += 1
            print(f"  step={episode_length}  reward={step_reward:.4f}  done={done}")

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        print(f"  total reward={episode_reward:.3f}  length={episode_length}")

    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_length = np.mean(episode_lengths)

    print(f"\nEpisodes : {len(episode_rewards)}")
    print(
        f"Reward   : {mean_reward:.3f} ± {std_reward:.3f}"
        f"  (min {min(episode_rewards):.3f} / max {max(episode_rewards):.3f})"
    )
    print(f"Length   : {mean_length:.1f} steps")
    if video_path is not None:
        print(f"Video    : {video_path}.mp4")

    env.close()


if __name__ == "__main__":
    main()
