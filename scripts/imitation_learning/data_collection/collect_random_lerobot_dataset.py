#!/usr/bin/env python3
"""
Data collection script for AGX Cave environments that saves data in LeRobot dataset format.

This script allows you to collect demonstration data from AGX Cave environments and save it
in the LeRobot dataset format, which can then be used directly with LeRobot's training algorithms.

Usage:
    python collect_lerobot_dataset.py --env_cfg RockCapturingEnvCfg --dataset_name agx_excavator_demo --num_episodes 50

Features:
- Compatible with AGX Cave ManagerBasedEnv environments
- Saves data in LeRobot dataset format with proper metadata
- Supports image observations from cameras
- Handles state observations and actions
- Configurable episode collection parameters
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch
from omegaconf import DictConfig

# AGX Cave imports
import agxcave.agxtasks
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg

# LeRobot imports
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DEFAULT_FEATURES

logger = logging.getLogger(__name__)


def get_features_from_env(env) -> dict[str, dict[str, Any]]:
    """Extract feature definitions from the AGX Cave environment for LeRobot dataset.

    Uses the gym spaces to infer shapes and types to avoid runtime heuristics.
    """
    features: dict[str, dict[str, Any]] = {}

    obs_space = env.observation_space
    action_space = env.action_space

    # Observation features
    if isinstance(obs_space, gym.spaces.Dict):
        for key, space in obs_space.spaces.items():
            is_image_like = key.startswith("camera") or ("image" in key.lower()) or ("rgb" in key.lower())
            if is_image_like and isinstance(space, gym.spaces.Box) and len(space.shape) == 3:
                h, w, c = space.shape
                features[f"observation.{key}"] = {
                    "dtype": "video",
                    "shape": (c, h, w),  # CHW for LeRobot videos
                    "names": ["channel", "height", "width"],
                }
            elif isinstance(space, gym.spaces.Box):
                features[f"observation.{key}"] = {
                    "dtype": "float32",
                    "shape": space.shape,
                    "names": [f"{key}_{i}" for i in range(space.shape[0])] if len(space.shape) == 1 else None,
                }
    elif isinstance(obs_space, gym.spaces.Box):
        features["observation.state"] = {
            "dtype": "float32",
            "shape": obs_space.shape,
            "names": [f"state_{i}" for i in range(obs_space.shape[0])] if len(obs_space.shape) == 1 else None,
        }

    # Action features
    if isinstance(action_space, gym.spaces.Box):
        features["action"] = {
            "dtype": "float32",
            "shape": action_space.shape,
            "names": [f"action_{i}" for i in range(action_space.shape[0])] if len(action_space.shape) == 1 else None,
        }

    return features


def build_frame_from_features(features: dict[str, dict[str, Any]], obs: Any, action: Any) -> dict[str, Any]:
    """Encode a frame based on the provided features schema to avoid ad-hoc conditionals."""
    frame: dict[str, Any] = {}

    # Normalize tensors to numpy
    if isinstance(action, torch.Tensor):
        action = action.numpy()

    # Handle dict or single observation
    if isinstance(obs, dict):
        for full_key, meta in features.items():
            if not full_key.startswith("observation."):
                continue
            # Extract source key in env obs dict
            src_key = full_key.split("observation.", 1)[1]
            if src_key not in obs:
                continue
            value = obs[src_key]
            if isinstance(value, torch.Tensor):
                value = value.numpy()

            dtype = meta.get("dtype")
            shape = meta.get("shape")

            if dtype == "video" and isinstance(shape, (list, tuple)) and len(shape) == 3:
                # Expect env images are HWC; convert to CHW
                if value.ndim == 3:
                    frame[full_key] = np.transpose(value, (2, 0, 1))
                else:
                    frame[full_key] = value
            else:
                # Default: ensure 1D when needed
                frame[full_key] = value.squeeze().flatten() if value.ndim > 1 else value.squeeze()
    else:
        # Single observation case
        value = obs
        if isinstance(value, torch.Tensor):
            value = value.numpy()
        # Map to the only observation feature key if present, else fallback
        obs_keys = [k for k in features.keys() if k.startswith("observation.")]
        target_key = obs_keys[0] if len(obs_keys) > 0 else "observation.state"
        frame[target_key] = value.squeeze().flatten() if value.ndim > 1 else value.squeeze()

    # Add action
    frame["action"] = action

    return frame


def collect_episode(env, dataset: LeRobotDataset, task_name: str = "collect_data", features: Optional[dict[str, dict[str, Any]]] = None) -> bool:
    """
    Collect a single episode of data from the environment.
    
    Args:
        env: AGX Cave environment
        dataset: LeRobot dataset to save data to
        task_name: Name of the task being performed
        
    Returns:
        True if episode was collected successfully, False otherwise
    """
    obs, info = env.reset()
    done = False
    truncated = False
    step_count = 0
    
    logger.info("Starting episode collection...")
    
    # If features not provided, derive once
    if features is None:
        features = get_features_from_env(env)

    while not (done or truncated):
        # Get action (for now, use random action - you can replace with policy/teleoperation)
        action = env.action_space.sample()
        
        # Build frame based on features schema
        frame = build_frame_from_features(features, obs, action)
        
        # Add frame to dataset
        timestamp = step_count / 60.0  # 60 FPS = 1/60 seconds per frame
        dataset.add_frame(frame, task_name, timestamp)
        
        # Take step in environment
        obs, reward, done, truncated, info = env.step(action)
        step_count += 1
        
        if step_count % 100 == 0:
            logger.info(f"Collected {step_count} frames...")
    
    logger.info(f"Episode completed with {step_count} frames")
    return True


def main():
    parser = argparse.ArgumentParser(description="Collect LeRobot dataset from AGX Cave environment")
    parser.add_argument("--task", type=str, default="Rock-Capturing-v0", 
                       help="Name of the gym environment (e.g., Rock-Capturing-v0)")
    parser.add_argument("--dataset_name", type=str, required=True,
                       help="Name for the dataset (will be used as repo_id)")
    parser.add_argument("--num_episodes", type=int, default=10,
                       help="Number of episodes to collect")
    parser.add_argument("--fps", type=int, default=60,
                       help="Frames per second for the dataset")
    parser.add_argument("--output_dir", type=str, default="./datasets",
                       help="Output directory for the dataset")
    parser.add_argument("--overwrite", action="store_true",
                       help="Overwrite existing dataset if it exists")
    parser.add_argument("--robot_type", type=str, default="agx_excavator",
                       help="Robot type identifier")
    parser.add_argument("--task_name", type=str, default="excavation_demo",
                       help="Task name for the collected episodes")
    parser.add_argument("--headless", action="store_true",
                       help="Run simulation in headless mode")
    parser.add_argument(
        "agx_args",
        nargs=argparse.REMAINDER,
        help=(
            "All remaining flags after '--' go to AGX. \n"
            "For example: -- --useShadows --captureVideo 1. \n"
            "See agxViewer --help for available agx args."
        ),
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO, force=True)
    
    # Setup output directory path
    output_path = Path(args.output_dir) / args.dataset_name
    
    # Handle existing directory
    if output_path.exists():
        if args.overwrite:
            import shutil
            logger.info(f"Removing existing dataset directory: {output_path}")
            shutil.rmtree(output_path)
        else:
            logger.error(f"Dataset directory already exists: {output_path}")
            logger.error("Use --overwrite to overwrite existing dataset, or choose a different name")
            return
    
    # Create parent directory only
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Setup render mode
    if args.headless:
        render_mode = None
    else:
        render_mode = "human"
    
    # Create environment using gym.make (like random_agent.py)
    logger.info(f"Creating environment: {args.task}")
    cfg = parse_env_cfg(args.task, device="cpu", headless=args.headless, render_mode=render_mode)
    env = gym.make(args.task, cfg=cfg, agx_args=args.agx_args)
    
    # Get features from environment
    logger.info("Extracting features from environment...")
    features = get_features_from_env(env)
    logger.info(f"Detected features: {list(features.keys())}")
    
    # Create LeRobot dataset
    logger.info(f"Creating LeRobot dataset: {args.dataset_name}")
    dataset = LeRobotDataset.create(
        repo_id=args.dataset_name,
        fps=args.fps,
        features=features,
        root=str(output_path),
        robot_type=args.robot_type,
        use_videos=True,  # Use video compression for images
    )
    
    # Collect episodes
    logger.info(f"Starting collection of {args.num_episodes} episodes...")
    successful_episodes = 0
    
    try:
        for episode_idx in range(args.num_episodes):
            logger.info(f"Collecting episode {episode_idx + 1}/{args.num_episodes}")
            
            if collect_episode(env, dataset, args.task_name):
                # Save the episode
                dataset.save_episode()
                successful_episodes += 1
                logger.info(f"Episode {episode_idx + 1} saved successfully")
            else:
                logger.error(f"Failed to collect episode {episode_idx + 1}")
                
    except KeyboardInterrupt:
        logger.info("Collection interrupted by user")
    except Exception as e:
        logger.error(f"Error during collection: {e}")
        raise
    finally:
        env.close()
    
    logger.info(f"Collection completed! Successfully collected {successful_episodes} episodes")
    logger.info(f"Dataset saved to: {output_path}")
    
    # Print dataset info
    logger.info("Dataset info:")
    logger.info(f"  Total episodes: {dataset.meta.total_episodes}")
    logger.info(f"  Total frames: {dataset.meta.total_frames}")
    logger.info(f"  FPS: {dataset.meta.fps}")
    logger.info(f"  Features: {list(dataset.meta.features.keys())}")


if __name__ == "__main__":
    main()