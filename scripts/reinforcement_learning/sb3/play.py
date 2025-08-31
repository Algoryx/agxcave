# Karam Daaboul | daaboul@fzi.de

import argparse
import os
import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
import gymnasium as gym

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxrl.sb3 import get_task_and_clean_args
from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper
import agxcave.agxtasks  # noqa: F401 - task registration

def add_play_args(parser):
    parser.add_argument("--task", type=str, default=None, help="Name of the task.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained model checkpoint (.zip file)")
    parser.add_argument("--num_episodes", type=int, default=10, help="Number of episodes to evaluate")
    parser.add_argument("--video", action="store_true", default=False, help="Record video during evaluation")
    parser.add_argument("--deterministic", action="store_true", default=False, help="Use deterministic policy")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run on")
    parser.add_argument("--vec_normalize_path", type=str, default=None, help="Path to VecNormalize statistics")
    parser.add_argument("agx_args", nargs=argparse.REMAINDER, help="Additional AGX arguments")


parser = argparse.ArgumentParser(description="Evaluate trained SB3 agent in AGX Cave environments.")
add_play_args(parser)
task_name, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])

@hydra_task_config(task_name, "sb3_cfg_entry_point")
def main(env_cfg, agent_cfg):
    env_cfg.sim.headless = False
    cfg = parse_env_cfg(task_name, device="cpu", headless=False, render_mode="human")
    
    agx_args = list(args_cli.agx_args) if args_cli.agx_args else []
    if args_cli.video:
        checkpoint_dir = os.path.dirname(args_cli.checkpoint)
        video_dir = os.path.join(checkpoint_dir, "video")
        os.makedirs(video_dir, exist_ok=True)
        video_path = os.path.join(video_dir, "output")
        
        if "--captureVideo" not in agx_args:
            agx_args.extend(["--captureVideo", "1"])
        if "--videoName" not in agx_args:
            agx_args.extend(["--videoName", video_path])
    
    base_env = gym.make(task_name, cfg=cfg, render_mode="human", agx_args=agx_args)
    wrapped_env = EpisodeStatsWrapper(base_env)
    env = DummyVecEnv([lambda: wrapped_env])
    
    if args_cli.vec_normalize_path:
        env = VecNormalize(
            env,
            training=False,
            norm_obs=True,
            norm_reward=False,
            clip_obs=agent_cfg.get('clip_obs', 10.0),
            gamma=agent_cfg['gamma']
        )
        env = VecNormalize.load(args_cli.vec_normalize_path, env)
        env.training = False
        env.norm_reward = False
    
    model = PPO.load(args_cli.checkpoint, env=env, device=args_cli.device)
    
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(args_cli.num_episodes):
        print(f"Episode {episode + 1}/{args_cli.num_episodes}")
        
        obs = env.reset()
        episode_reward = 0.0
        episode_length = 0
        done = False
        
        while not done:
            action, _states = model.predict(obs, deterministic=args_cli.deterministic)
            obs, reward, done, info = env.step(action)
            
            if isinstance(reward, np.ndarray):
                reward = reward[0]
            if isinstance(done, np.ndarray):
                done = done[0]
            
            episode_reward += reward
            episode_length += 1
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        print(f"  Reward: {episode_reward:.3f}, Length: {episode_length} steps")
    
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_length = np.mean(episode_lengths)
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Episodes: {args_cli.num_episodes}")
    print(f"Mean reward: {mean_reward:.3f} +/- {std_reward:.3f}")
    print(f"Mean length: {mean_length:.1f} steps")
    print(f"Min/Max reward: {min(episode_rewards):.3f}/{max(episode_rewards):.3f}")
    
    if args_cli.video:
        checkpoint_dir = os.path.dirname(args_cli.checkpoint)
        video_path = os.path.join(checkpoint_dir, "video", "output.mp4")
        print(f"Video saved to: {video_path}")
    
    print("="*50)
    
    env.close()


if __name__ == "__main__":
    main()