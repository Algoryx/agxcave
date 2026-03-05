# Karam Daaboul | daaboul@fzi.de

"""Evaluate a trained Safe-RL agent in AGX Cave environments."""

import argparse
import os
import sys
import time
import torch
import numpy as np
import gymnasium as gym
from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxenvs.sim.simulation_context import ExitException
from agxcave.agxrl.saferl.vecenv_wrapper import SubprocSafeRlWrapper
import agxcave.agxtasks  # noqa: F401 - task registration

AGENT_ENTRY_POINTS = {
    "ppo": "saferl_cfg_entry_point",
    "sac": "saferl_sac_cfg_entry_point",
}


def add_play_args(parser):
    parser.add_argument("--task", type=str, default=None, help="Name of the task.")
    parser.add_argument("--algorithm", type=str, default="ppo", choices=["ppo", "sac"], help="Algorithm used during training (default: ppo)")
    parser.add_argument("--load_run", type=str, required=True, help="Run timestamp (e.g., 2026-03-02_23-02-27)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model iteration (e.g., 5000). If not provided, uses latest.")
    parser.add_argument("--num_episodes", type=int, default=10, help="Number of episodes to evaluate")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run on")
    parser.add_argument("--deterministic", action="store_true", default=False, help="Use deterministic policy")
    parser.add_argument("--video", action="store_true", default=False, help="Record video")
    parser.add_argument("--headless", action="store_true", help="Run in headless mode (no viewer)")
    parser.add_argument("agx_args", nargs=argparse.REMAINDER, help="Additional AGX arguments")


def get_task_and_clean_args():
    """Parse CLI args and remove custom args before Hydra processes them."""
    task_name = None
    original_argv = sys.argv.copy()
    cleaned_argv = [sys.argv[0]]

    i = 1
    while i < len(original_argv):
        arg = original_argv[i]
        if arg == "--task" and i + 1 < len(original_argv):
            task_name = original_argv[i + 1]
            i += 2
        elif arg in ["--deterministic", "--video", "--headless"]:
            i += 1
        elif arg in ["--load_run", "--checkpoint", "--num_episodes", "--device", "--algorithm"]:
            if i + 1 < len(original_argv):
                i += 2
            else:
                i += 1
        else:
            cleaned_argv.append(arg)
            i += 1

    sys.argv = cleaned_argv
    return task_name, original_argv


def find_latest_model(run_dir):
    """Find the latest model_*.pt file in a run directory."""
    model_files = [f for f in os.listdir(run_dir) if f.startswith("model_") and f.endswith(".pt")]
    if not model_files:
        raise FileNotFoundError(f"No model files found in {run_dir}")
    iterations = []
    for f in model_files:
        try:
            it = int(f.replace("model_", "").replace(".pt", ""))
            iterations.append((it, f))
        except ValueError:
            continue
    if not iterations:
        raise FileNotFoundError(f"No valid model files found in {run_dir}")
    iterations.sort(key=lambda x: x[0], reverse=True)
    return iterations[0][1], iterations[0][0]


class PolicyObsWrapper(gym.ObservationWrapper):
    """Extract the 'policy' field from dict observations."""

    def __init__(self, env):
        super().__init__(env)
        policy_space = env.observation_space["policy"]
        self.observation_space = policy_space

    def observation(self, observation):
        policy_obs = observation["policy"]
        if torch.is_tensor(policy_obs):
            policy_obs = policy_obs.squeeze(0)
        return policy_obs


def make_env(task: str, env_cfg, render_mode: str | None, agx_args: list[str]):
    """Create a single environment factory for vector wrapper."""

    def _init():
        env = gym.make(task, cfg=env_cfg, render_mode=render_mode, agx_args=agx_args)
        env = PolicyObsWrapper(env)
        return env

    return _init


parser = argparse.ArgumentParser(description="Evaluate trained Safe-RL agent.")
add_play_args(parser)
task_name, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])

AGENT = AGENT_ENTRY_POINTS[args_cli.algorithm]


@hydra_task_config(task_name, AGENT)
def main(env_cfg, agent_cfg):
    # Determine run directory: logs/saferl/<task>/<algorithm>/<load_run>
    candidates = [
        os.path.join("logs", "saferl", task_name, args_cli.algorithm, args_cli.load_run),
        os.path.join("logs", "saferl", args_cli.load_run),
        args_cli.load_run,
    ]

    run_dir = None
    for candidate in candidates:
        if os.path.isdir(candidate):
            run_dir = candidate
            break

    if run_dir is None:
        raise FileNotFoundError(
            f"Run directory not found. Tried:\n  " + "\n  ".join(candidates)
        )

    # Find model checkpoint
    if args_cli.checkpoint is None:
        model_file, model_iter = find_latest_model(run_dir)
        print(f"Using latest model: {model_file} (iteration {model_iter})")
    else:
        model_file = f"model_{args_cli.checkpoint}.pt"
        model_iter = int(args_cli.checkpoint)

    model_path = os.path.join(run_dir, model_file)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print(f"Run directory: {run_dir}")
    print(f"Loading model: {model_path}")

    headless = args_cli.headless
    render_mode = None if headless else "human"
    cfg = parse_env_cfg(task_name, device="cpu", headless=headless, render_mode=render_mode)

    # Match training sim settings exactly. `parse_env_cfg()` does not apply
    # `render_mode=None`, so set the sim flags explicitly here.
    cfg.sim.headless = headless
    cfg.sim.render_mode = None if headless else "human"
    cfg.sim.device = "cpu"
    cfg.sim.dt = 1.0 / 60.0
    cfg.decimation = 2
    cfg.sim.render_interval = cfg.decimation

    agx_args = list(args_cli.agx_args) if args_cli.agx_args else []
    if args_cli.video:
        video_dir = os.path.join(run_dir, "video")
        os.makedirs(video_dir, exist_ok=True)
        video_path = os.path.join(video_dir, f"eval_{int(time.time())}")
        if "--captureVideo" not in agx_args:
            agx_args.extend(["--captureVideo", "1"])
        if "--videoName" not in agx_args:
            agx_args.extend(["--videoName", video_path])

    # Create env using same vector-wrapper style as training (single env).
    env_fns = [make_env(task_name, cfg, render_mode, agx_args)]
    env = SubprocSafeRlWrapper(env_fns, cfg=cfg, clip_actions=None, use_subproc=False)

    obs_space = env.observation_space
    num_obs = obs_space.shape[0]
    num_actions = env.action_space.shape[0]

    device = args_cli.device

    # Load checkpoint
    loaded = torch.load(model_path, map_location=device, weights_only=False)

    # Build policy matching the training config
    policy_cfg = agent_cfg.to_dict()["policy"]
    policy_class_name = policy_cfg.pop("class_name", "ActorCritic")

    if args_cli.algorithm == "sac":
        from safe_rl.modules import SACActorCritic
        policy = SACActorCritic(num_obs, num_obs, num_actions, **policy_cfg).to(device)
    else:
        from safe_rl.modules import ActorCritic
        policy = ActorCritic(num_obs, num_obs, num_actions, **policy_cfg).to(device)

    policy.load_state_dict(loaded["model_state_dict"])
    policy.eval()

    # Optional obs normalizer
    obs_normalizer = torch.nn.Identity()
    if getattr(agent_cfg, "empirical_normalization", False) and "obs_norm_state_dict" in loaded:
        from safe_rl.modules import EmpiricalNormalization
        obs_normalizer = EmpiricalNormalization(shape=[num_obs]).to(device)
        obs_normalizer.load_state_dict(loaded["obs_norm_state_dict"])
        obs_normalizer.eval()

    print(f"\nEvaluating for {args_cli.num_episodes} episodes...")
    print(f"Algorithm: {args_cli.algorithm.upper()}, Device: {device}")
    print("-" * 50)

    episode_rewards = []
    episode_lengths = []

    for episode in range(args_cli.num_episodes):
        print(f"Episode {episode + 1}/{args_cli.num_episodes}")

        obs, _ = env.reset()
        if not torch.is_tensor(obs):
            obs = torch.tensor(obs, dtype=torch.float32)
        obs = obs.to(device)

        episode_reward = 0.0
        episode_length = 0
        done = False

        while not done:
            with torch.no_grad():
                obs_normalized = obs_normalizer(obs)
                action = policy.act_inference(obs_normalized)

            try:
                obs, reward, dones, info = env.step(action)
            except ExitException as e:
                print(e)
                break

            if not torch.is_tensor(obs):
                obs = torch.tensor(obs, dtype=torch.float32)
            obs = obs.to(device)

            step_done = bool(dones[0].item()) if torch.is_tensor(dones) else bool(dones[0])
            step_reward = float(reward[0].item()) if torch.is_tensor(reward) else float(reward[0])
            done = step_done
            episode_reward += step_reward
            episode_length += 1
            print(f"  step={episode_length} reward={step_reward:.4f} done={done}")

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        print(f"  Reward: {episode_reward:.3f}, Length: {episode_length} steps")

    # Print results
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_length = np.mean(episode_lengths)

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Model: {model_path}")
    print(f"Episodes: {len(episode_rewards)}")
    print(f"Mean reward: {mean_reward:.3f} +/- {std_reward:.3f}")
    print(f"Mean length: {mean_length:.1f} steps")
    print(f"Min/Max reward: {min(episode_rewards):.3f} / {max(episode_rewards):.3f}")

    if args_cli.video:
        print(f"\nVideo saved to: {video_path}.mp4")

    print("=" * 50)

    env.close()


if __name__ == "__main__":
    main()
