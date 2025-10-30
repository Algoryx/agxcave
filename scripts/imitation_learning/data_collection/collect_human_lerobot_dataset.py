# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations

import argparse
import logging
import importlib
import shutil
from pathlib import Path

import gymnasium as gym
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import agxcave.agxtasks  # registers tasks
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxrl.lerobot.dataset_utils import (
    build_frame_from_features,
    get_features_from_env
)


logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Collect human demonstration LeRobot dataset from AGX Cave"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="Rock-Capturing-v0",
        help="Name of the gym environment (e.g., Rock-Capturing-v0)",
    )
    parser.add_argument(
        "--device",
        choices=["keyboard", "joystick"],
        default="joystick",
        help="Teleoperation device type",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        help="Name for the dataset (will be used as repo_id)",
    )
    parser.add_argument(
        "--num_episodes", type=int, default=10, help="Number of episodes to collect"
    )
    parser.add_argument("--fps", type=int, default=60, help="Frames per second for the dataset")
    parser.add_argument(
        "--output_dir", type=str, default="./datasets", help="Output directory for the dataset"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing dataset if it exists"
    )
    parser.add_argument(
        "--robot_type", type=str, default="agx_excavator", help="Robot type identifier"
    )
    parser.add_argument(
        "--task_name",
        type=str,
        default="excavation_demo",
        help="Task name for the collected episodes",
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

    # Setup output directory path
    output_path = Path(args.output_dir) / args.dataset_name
    # Handle existing directory
    if output_path.exists():
        if args.overwrite:
            logger.info(f"Removing existing dataset directory: {output_path}")
            shutil.rmtree(output_path)
        else:
            logger.error(f"Dataset directory already exists: {output_path}")
            logger.error(
                "Use --overwrite to overwrite existing dataset, or choose a different name"
            )
            return
    # Create parent directory only
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create environment using gym.make (like teleoperation_agent.py)
    logger.info(f"Creating environment: {args.task}")
    cfg = parse_env_cfg(args.task, device="cpu", headless=False, render_mode="human")

    # Load teleoperation config from registry
    task_spec = gym.spec(args.task)
    teleop_entry_point = task_spec.kwargs.get("teleoperation_cfg_entry_point")
    if not teleop_entry_point:
        raise RuntimeError(f"No teleoperation config for task: {args.task}")

    teleop_module = importlib.import_module(teleop_entry_point)
    if not hasattr(teleop_module, "create_env_cfg_with_teleoperation"):
        raise RuntimeError("Teleoperation module missing create_env_cfg_with_teleoperation")

    cfg = teleop_module.create_env_cfg_with_teleoperation(cfg, args.device)
    # disable stats to screen because it slows things down.
    cfg.scene.scene_decorator.actions_to_screen = False
    cfg.scene.scene_decorator.observations_to_screen = False
    cfg.scene.scene_decorator.rewards_to_screen = False
    logger.info(f"Teleoperation enabled: {args.device}")

    env = gym.make(args.task, cfg=cfg, agx_args=args.agx_args)

    # Create data collector
    logger.info("Creating human data collector...")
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
    logger.info("Use teleoperation controls to demonstrate the task:")

    successful_episodes = 0
    man_env: ManagerBasedEnv = env.unwrapped  # type: ignore

    try:
        for episode_idx in range(args.num_episodes):
            logger.info(f"\n{'='*50}")
            logger.info(f"Collecting episode {episode_idx + 1}/{args.num_episodes}")
            logger.info(f"{'='*50}")

            # Custom episode collection with video recording
            obs, info = env.reset()
            done = False
            truncated = False
            step_count = 0

            logger.info("Starting human demonstration episode collection...")
            logger.info(
                "Use teleoperation controls to demonstrate the task. "
                "Press 't' (keyboard) or L2 button (joystick) to end episode early, "
                "or Ctrl+C to interrupt."
            )

            try:
                while not (done or truncated):
                    # Get action from human teleoperation (pass None to use teleoperation)
                    obs, reward, done, truncated, info = env.step(None)

                    # Get the actual action that was executed from the environment
                    action = man_env.action_manager.action.numpy()

                    # Build frame for LeRobot dataset
                    frame = build_frame_from_features(features, obs, action)
                    frame['task'] = args.task_name

                    # Add frame to dataset
                    # timestamp = step_count / args.fps
                    dataset.add_frame(frame)

                    step_count += 1

                    # Log teleoperation control info if available
                    if info.get("teleop_override", 0):
                        logger.debug(f"Step {step_count}: Teleoperation action executed: {action}")

                    if step_count % 100 == 0:
                        logger.info(f"Collected {step_count} frames...")

                    # Check for episode termination from teleoperation
                    if info.get("teleop_terminate_episode", False):
                        logger.info("Episode terminated by teleoperation command")
                        break

            except KeyboardInterrupt:
                logger.info("Episode collection interrupted by user")
                if step_count == 0:
                    continue

            logger.info(f"Episode completed with {step_count} frames")

            # Save the episode to dataset
            if step_count > 0:
                dataset.save_episode()
                successful_episodes += 1
                logger.info(f"Episode {episode_idx + 1} saved to dataset successfully")
            else:
                logger.error(f"Failed to collect episode {episode_idx + 1} - no frames collected")

    except KeyboardInterrupt:
        logger.info("Collection interrupted by user")
    except Exception as e:
        logger.error(f"Error during collection: {e}")
        raise
    finally:
        env.close()
        dataset.finalize()

    logger.info(f"\n{'='*50}")
    logger.info(f"Collection completed! Successfully collected {successful_episodes} " f"episodes")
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
