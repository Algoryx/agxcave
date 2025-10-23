# Karam Daaboul | daaboul@fzi.de

import argparse
import logging
import importlib
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import agxcave.agxtasks  # registers tasks
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxrl.lerobot import HumanDataCollector
from agxcave.agxrl.lerobot.dataset_utils import build_frame_from_features



logger = logging.getLogger(__name__)


def save_video(frames, output_path, fps=30):
    """Save a list of frames as an MP4 video."""
    if not frames:
        logger.warning("No frames to save")
        return

    # Get frame dimensions
    height, width = frames[0].shape[:2]

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    # Write frames
    for frame in frames:
        # Convert RGB to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)

    # Release everything
    out.release()
    logger.info(f"Video saved to {output_path}")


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
        "--headless", action="store_true", help="Run simulation in headless mode (not recommended)"
    )
    parser.add_argument(
        "--save_video",
        action="store_true",
        help="Save camera images as MP4 videos in dataset folder",
    )
    parser.add_argument(
        "--video_fps", type=int, default=10, help="Video FPS (separate from dataset FPS)"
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
                "Use --overwrite to overwrite existing dataset, or choose a different name"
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
    cfg = parse_env_cfg(args.task, device="cpu", headless=args.headless, render_mode=render_mode)

    # Load teleoperation config from registry
    task_spec = gym.spec(args.task)
    teleop_entry_point = task_spec.kwargs.get("teleoperation_cfg_entry_point")
    if not teleop_entry_point:
        raise RuntimeError(f"No teleoperation config for task: {args.task}")

    teleop_module = importlib.import_module(teleop_entry_point)
    if not hasattr(teleop_module, "create_env_cfg_with_teleoperation"):
        raise RuntimeError("Teleoperation module missing create_env_cfg_with_teleoperation")

    cfg = teleop_module.create_env_cfg_with_teleoperation(cfg, args.device)
    logger.info(f"Teleoperation enabled: {args.device}")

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
    # logger.info("- Keyboard: Use F1-F8 keys and arrows for joint control")
    # logger.info("- Joystick: Use analog sticks and triggers for control")
    # logger.info("- Press 't' (keyboard) or L2 (joystick) to terminate episode")
    # logger.info(
    #    "- Press Ctrl+C during an episode to end it early "
    #    "and move to the next one"
    # )

    successful_episodes = 0

    try:
        for episode_idx in range(args.num_episodes):
            logger.info(f"\n{'='*50}")
            logger.info(f"Collecting episode {episode_idx + 1}/{args.num_episodes}")
            logger.info(f"{'='*50}")

            # Initialize video recording if enabled
            frames = []
            if args.save_video:
                logger.info("Video recording enabled for this episode")

            # Custom episode collection with video recording
            obs, info = env.reset()
            done = False
            truncated = False
            step_count = 0

            # Check if camera is available and capture first frame
            has_camera = isinstance(obs, dict) and "camera" in obs and args.save_video
            if has_camera:
                logger.info("Camera detected - collecting frames")
                # Add first frame
                if "rgb" in obs["camera"]:
                    frame = obs["camera"]["rgb"]
                    if hasattr(frame, "numpy"):
                        frame = frame.numpy()
                    # Convert from (3, H, W) to (H, W, 3) and scale to 0-255
                    frame = np.transpose(frame, (1, 2, 0))
                    frame = (frame * 255).astype(np.uint8)
                    frames.append(frame)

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
                    action = collector._extract_action_from_info(info)

                    # Build frame for LeRobot dataset
                    frame = build_frame_from_features(features, obs, action)
                    frame['task'] = args.task_name

                    # Add frame to dataset
                    timestamp = step_count / args.fps
                    dataset.add_frame(frame)

                    # Collect video frame
                    if has_camera and isinstance(obs, dict) and "camera" in obs:
                        if "rgb" in obs["camera"]:
                            frame_img = obs["camera"]["rgb"]
                            if hasattr(frame_img, "numpy"):
                                frame_img = frame_img.numpy()
                            frame_img = np.transpose(frame_img, (1, 2, 0))
                            frame_img = (frame_img * 255).astype(np.uint8)
                            frames.append(frame_img)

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

                # Save video if enabled (in same folder as dataset)
                if has_camera and frames:
                    video_path = output_path / f"episode_{episode_idx+1:03d}.mp4"
                    save_video(frames, video_path, args.video_fps)
                    logger.info(f"Saved {len(frames)} frames to {video_path}")
            else:
                logger.error(f"Failed to collect episode {episode_idx + 1} - no frames collected")

    except KeyboardInterrupt:
        logger.info("Collection interrupted by user")
    except Exception as e:
        logger.error(f"Error during collection: {e}")
        raise
    finally:
        env.close()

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
