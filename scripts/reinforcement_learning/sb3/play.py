# Karam Daaboul | daaboul@fzi.de

import argparse
import logging
import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxrl.sb3 import create_sb3_env, get_task_and_clean_args
import agxcave.agxtasks  # noqa: F401 - task registration

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def add_play_args(parser):
    """Add play-specific arguments to parser."""
    parser.add_argument("--task", type=str, default=None, help="Name of the task.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained model checkpoint (.zip file)")
    parser.add_argument("--num_episodes", type=int, default=10,
                        help="Number of episodes to evaluate")
    parser.add_argument("--video", action="store_true", default=False,
                        help="Record video during evaluation")
    parser.add_argument("--video_length", type=int, default=200,
                        help="Length of recorded videos in steps")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for evaluation")
    parser.add_argument("--deterministic", action="store_true", default=False,
                        help="Use deterministic policy (no exploration)")
    parser.add_argument("--device", type=str, default="cpu",
                        choices=["cpu", "cuda"],
                        help="Device to run evaluation on")
    parser.add_argument("--render", action="store_true", default=True,
                        help="Enable rendering/visualization")
    parser.add_argument("--vec_normalize_path", type=str, default=None,
                        help="Path to VecNormalize statistics (.pkl file)")


# Parse CLI arguments and clean them for Hydra
parser = argparse.ArgumentParser(description="Evaluate trained SB3 agent in AGX Cave environments.")
add_play_args(parser)

task_name, original_argv = get_task_and_clean_args()
args_cli = parser.parse_args(original_argv[1:])

@hydra_task_config(task_name, "sb3_cfg_entry_point")
def main(env_cfg, agent_cfg):
    """Evaluate trained SB3 policy."""
    logger.info("Starting SB3 policy evaluation with AGX Cave environments")
    
    # Force rendering on for evaluation
    env_cfg.sim.headless = False
    
    # Set random seeds for reproducibility
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    
    # Log configuration
    logger.info("Evaluation Configuration:")
    logger.info(f"  - Task: {task_name}")
    logger.info(f"  - Checkpoint: {args_cli.checkpoint}")
    logger.info(f"  - Episodes: {args_cli.num_episodes}")
    logger.info(f"  - Device: {args_cli.device}")
    logger.info(f"  - Deterministic: {args_cli.deterministic}")
    logger.info(f"  - Seed: {args_cli.seed}")
    
    # Create single evaluation environment with proper render mode
    logger.info("Creating evaluation environment...")
    
    # Enable rendering in the base environment configuration
    if args_cli.render:
        env_cfg.sim.headless = False
    
    # Create environment using the same method as random_agent.py for proper rendering
    from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
    import gymnasium as gym
    
    # Parse environment config properly like random_agent.py does
    render_mode = "human" if args_cli.render else None
    cfg = parse_env_cfg(task_name, device="cpu", headless=False, render_mode=render_mode)
    
    # Create base environment with proper rendering
    base_env = gym.make(task_name, cfg=cfg)
    
    # Apply the same wrappers as training (without Monitor to avoid issues)
    from agxcave.agxrl.sb3.wrappers import EpisodeStatsWrapper
    wrapped_env = EpisodeStatsWrapper(base_env)
    
    # Set seed
    if args_cli.seed is not None:
        try:
            wrapped_env.seed(args_cli.seed)
        except (AttributeError, NotImplementedError):
            pass
    
    # Wrap with DummyVecEnv for single environment (no multiprocessing)
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    env = DummyVecEnv([lambda: wrapped_env])
    
    # Add VecNormalize if vec_normalize_path is provided (indicates normalization was used in training)
    if args_cli.vec_normalize_path:
        logger.info("Wrapping environment with VecNormalize for evaluation...")
        env = VecNormalize(
            env,
            training=False,  # Disable training mode for evaluation
            norm_obs=True,
            norm_reward=False,  # Don't normalize rewards during evaluation
            clip_obs=agent_cfg.get('clip_obs', 10.0),
            gamma=agent_cfg['gamma']
        )
    
    # Load VecNormalize statistics if provided
    if args_cli.vec_normalize_path:
        logger.info(f"Loading VecNormalize statistics from: {args_cli.vec_normalize_path}")
        env = VecNormalize.load(args_cli.vec_normalize_path, env)
        env.training = False  # Disable training mode for evaluation
        env.norm_reward = False  # Don't normalize rewards during evaluation
    
    logger.info(f"Environment created successfully")
    logger.info(f"Observation space: {env.observation_space}")
    logger.info(f"Action space: {env.action_space}")
    
    # Load trained model
    logger.info(f"Loading trained model from: {args_cli.checkpoint}")
    try:
        model = PPO.load(args_cli.checkpoint, env=env, device=args_cli.device)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    
    # Setup video recording if requested
    if args_cli.video:
        from stable_baselines3.common.vec_env import VecVideoRecorder
        video_folder = f"./evaluation_videos"
        env = VecVideoRecorder(
            env,
            video_folder,
            record_video_trigger=lambda x: True,  # Record all episodes
            video_length=args_cli.video_length,
            name_prefix="sb3_evaluation"
        )
        logger.info(f"Video recording enabled - saving to {video_folder}")
    
    # Evaluation statistics
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    
    logger.info("="*60)
    logger.info("STARTING EVALUATION")
    logger.info("="*60)
    
    try:
        for episode in range(args_cli.num_episodes):
            logger.info(f"Episode {episode + 1}/{args_cli.num_episodes}")
            
            obs = env.reset()
            episode_reward = 0.0
            episode_length = 0
            done = False
            
            while not done:
                # Predict action using trained policy
                action, _states = model.predict(
                    obs, 
                    deterministic=args_cli.deterministic
                )
                
                # Step environment
                obs, reward, done, info = env.step(action)
                
                # Handle vectorized environment outputs
                if isinstance(reward, np.ndarray):
                    reward = reward[0]
                if isinstance(done, np.ndarray):
                    done = done[0]
                
                episode_reward += reward
                episode_length += 1
                
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            logger.info(f"  Reward: {episode_reward:.3f}, Length: {episode_length} steps")
        
        # Calculate and display statistics
        mean_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)
        mean_length = np.mean(episode_lengths)
        success_rate = success_count / args_cli.num_episodes * 100
        
        logger.info("="*60)
        logger.info("EVALUATION RESULTS")
        logger.info("="*60)
        logger.info(f"Episodes evaluated: {args_cli.num_episodes}")
        logger.info(f"Mean reward: {mean_reward:.3f} +/- {std_reward:.3f}")
        logger.info(f"Mean episode length: {mean_length:.1f} steps")
        logger.info(f"Success rate: {success_rate:.1f}% ({success_count}/{args_cli.num_episodes})")
        logger.info(f"Min reward: {min(episode_rewards):.3f}")
        logger.info(f"Max reward: {max(episode_rewards):.3f}")
        
        if args_cli.video:
            logger.info(f"Videos saved to: {video_folder}")
        
        logger.info("="*60)
        
    except KeyboardInterrupt:
        logger.info("Evaluation interrupted by user")
    except Exception as e:
        logger.error(f"Evaluation failed with error: {e}")
        raise
    finally:
        env.close()
        logger.info("Environment closed")


if __name__ == "__main__":
    main()