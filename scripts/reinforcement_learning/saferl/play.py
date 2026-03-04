# Karam Daaboul | daaboul@fzi.de

"""Evaluate a trained Safe-RL agent in AGX Cave environments."""

import argparse
import os
import sys
import time
import torch
import numpy as np
import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper, KeyBoardListenerWrapper
from agxcave.agxenvs.sim.simulation_context import ExitException
import agxcave.agxtasks  # noqa: F401 - task registration

AGENT = "saferl_cfg_entry_point"


def add_play_args(parser):
    parser.add_argument("--task", type=str, default=None, help="Name of the task.")
    parser.add_argument("--load_run", type=str, required=True, help="Run timestamp (e.g., 2026-03-02_23-02-27)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model iteration (e.g., 5000). If not provided, uses latest.")
    parser.add_argument("--num_episodes", type=int, default=10, help="Number of episodes to evaluate")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run on")
    parser.add_argument("--deterministic", action="store_true", default=False, help="Use deterministic policy")
    parser.add_argument("--video", action="store_true", default=False, help="Record video")
    parser.add_argument("--experiment_name", type=str, default=None, help="Experiment folder name override")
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
        elif arg in ["--deterministic", "--video"]:
            i += 1
        elif arg in ["--load_run", "--checkpoint", "--num_episodes", "--device",
                      "--experiment_name"]:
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


parser = argparse.ArgumentParser(description="Evaluate trained Safe-RL agent.")
add_play_args(parser)
task_name, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])


@hydra_task_config(task_name, AGENT)
def main(env_cfg, agent_cfg):
    # Determine run directory
    experiment_name = args_cli.experiment_name or getattr(agent_cfg, 'experiment_name', '')

    candidates = []
    if experiment_name:
        candidates.append(os.path.join("logs", "saferl", experiment_name, args_cli.load_run))
    candidates.append(os.path.join("logs", "saferl", args_cli.load_run))
    candidates.append(args_cli.load_run)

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

    # Use parse_env_cfg for a clean config (same as SB3 play.py)
    cfg = parse_env_cfg(task_name, device="cpu", headless=False, render_mode="human")

    agx_args = list(args_cli.agx_args) if args_cli.agx_args else []
    if args_cli.video:
        video_dir = os.path.join(run_dir, "video")
        os.makedirs(video_dir, exist_ok=True)
        video_path = os.path.join(video_dir, f"eval_{int(time.time())}")
        if "--captureVideo" not in agx_args:
            agx_args.extend(["--captureVideo", "1"])
        if "--videoName" not in agx_args:
            agx_args.extend(["--videoName", video_path])

    # Create environment exactly like SB3 play.py
    base_env = gym.make(task_name, cfg=cfg, render_mode="human", agx_args=agx_args)
    wrapped_env = KeyBoardListenerWrapper(EpisodeStatsWrapper(base_env))
    env = DummyVecEnv([lambda: wrapped_env])

    device = args_cli.device

    # Load the safe_rl model and build the policy
    loaded = torch.load(model_path, map_location=device, weights_only=False)

    from safe_rl.modules import ActorCritic

    obs_space = base_env.observation_space
    if isinstance(obs_space, gym.spaces.Dict):
        num_obs = obs_space["policy"].shape[0]
    else:
        num_obs = obs_space.shape[0]

    action_space = base_env.action_space
    num_actions = action_space.shape[0]

    policy_cfg = agent_cfg.to_dict()["policy"]
    policy_cfg.pop("class_name", None)
    policy = ActorCritic(num_obs, num_obs, num_actions, **policy_cfg).to(device)
    policy.load_state_dict(loaded["model_state_dict"])
    policy.eval()

    # Optional: load observation normalizer
    obs_normalizer = torch.nn.Identity()
    if agent_cfg.empirical_normalization and "obs_norm_state_dict" in loaded:
        from safe_rl.modules import EmpiricalNormalization
        obs_normalizer = EmpiricalNormalization(shape=[num_obs]).to(device)
        obs_normalizer.load_state_dict(loaded["obs_norm_state_dict"])
        obs_normalizer.eval()

    print(f"\nEvaluating for {args_cli.num_episodes} episodes...")
    print(f"Device: {device}")
    print("-" * 50)

    episode_rewards = []
    episode_lengths = []
    exit_early = False

    for episode in range(args_cli.num_episodes):
        if exit_early:
            break

        print(f"Episode {episode + 1}/{args_cli.num_episodes}")

        obs = env.reset()
        episode_reward = 0.0
        episode_length = 0
        done = False

        while not done:
            # Convert obs to tensor for the policy
            if isinstance(obs, np.ndarray):
                obs_tensor = torch.tensor(obs, device=device, dtype=torch.float32)
            else:
                obs_tensor = obs

            with torch.no_grad():
                obs_normalized = obs_normalizer(obs_tensor)
                action = policy.act_inference(obs_normalized)

            action_np = action.cpu().numpy()

            try:
                obs, reward, done, info = env.step(action_np)
            except ExitException as e:
                print(e)
                exit_early = True
                break

            if isinstance(reward, np.ndarray):
                reward = reward[0]
            if isinstance(done, np.ndarray):
                done = done[0]

            episode_reward += reward
            episode_length += 1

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
