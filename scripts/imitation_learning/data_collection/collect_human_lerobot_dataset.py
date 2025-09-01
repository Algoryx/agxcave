# Karam Daaboul | daaboul@fzi.de

import argparse
import logging
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch

from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxrl.lerobot import  HumanDataCollector
import agxcave.agxtasks  # registers tasks
from lerobot.datasets.lerobot_dataset import LeRobotDataset

logger = logging.getLogger(__name__)



def main():
    parser = argparse.ArgumentParser(
        description="Collect human demonstration LeRobot dataset from AGX Cave"
    )
    parser.add_argument(
        "--task", type=str, default="Rock-Capturing-v0",
        help="Name of the gym environment (e.g., Rock-Capturing-v0)"
    )
    parser.add_argument(
        "--dataset_name", type=str, required=True,
        help="Name for the dataset (will be used as repo_id)"
    )
    parser.add_argument(
        "--num_episodes", type=int, default=10,
        help="Number of episodes to collect"
    )
    parser.add_argument(
        "--fps", type=int, default=60,
        help="Frames per second for the dataset"
    )
    parser.add_argument(
        "--output_dir", type=str, default="./datasets",
        help="Output directory for the dataset"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing dataset if it exists"
    )
    parser.add_argument(
        "--robot_type", type=str, default="agx_excavator",
        help="Robot type identifier"
    )
    parser.add_argument(
        "--task_name", type=str, default="excavation_demo",
        help="Task name for the collected episodes"
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Run simulation in headless mode (not recommended)"
    )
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
    
    # Warn if headless mode is requested for human demos
    if args.headless:
        logger.warning(
            "Headless mode is not recommended for human demonstrations "
            "as you won't be able to see what you're controlling!"
        )
    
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
            logger.error(
                "Use --overwrite to overwrite existing dataset, "
                "or choose a different name"
            )
            return
    
    # Create parent directory only
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Setup render mode - force human mode for teleoperation unless headless
    if args.headless:
        render_mode = None
    else:
        render_mode = "human"

    # Create environment using gym.make (like teleoperation_agent.py)
    logger.info(f"Creating environment: {args.task}")
    cfg = parse_env_cfg(
        args.task, device="cpu", headless=args.headless,
        render_mode=render_mode
    )
    env = gym.make(args.task, cfg=cfg, agx_args=args.agx_args)
    
    # Create data collector
    logger.info("Creating human data collector...")
    collector = HumanDataCollector(env)
    features = collector.features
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
    logger.info("Use teleoperation controls to demonstrate the task:")
    #logger.info("- Keyboard: Use F1-F8 keys and arrows for joint control")
    #logger.info("- Joystick: Use analog sticks and triggers for control")
    #logger.info("- Press 't' (keyboard) or L2 (joystick) to terminate episode")
    #logger.info(
    #    "- Press Ctrl+C during an episode to end it early "
    #    "and move to the next one"
    #)
    
    successful_episodes = 0
    
    try:
        for episode_idx in range(args.num_episodes):
            logger.info(f"\n{'='*50}")
            logger.info(
                f"Collecting episode {episode_idx + 1}/{args.num_episodes}"
            )
            logger.info(f"{'='*50}")
            
            if collector.collect_episode(dataset, args.task_name, features):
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
    
    logger.info(f"\n{'='*50}")
    logger.info(
        f"Collection completed! Successfully collected {successful_episodes} "
        f"episodes"
    )
    logger.info(f"Dataset saved to: {output_path}")
    
    # Print dataset info
    logger.info("Dataset info:")
    logger.info(f"  Total episodes: {dataset.meta.total_episodes}")
    logger.info(f"  Total frames: {dataset.meta.total_frames}")
    logger.info(f"  FPS: {dataset.meta.fps}")
    logger.info(f"  Features: {list(dataset.meta.features.keys())}")
    logger.info(f"{'='*50}")


if __name__ == "__main__":
    main()