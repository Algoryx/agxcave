"""Run interactive teleoperation episodes and report their termination causes."""

import argparse
import importlib
import logging
import os
import gymnasium as gym
import agxcave.agxtasks  # noqa: F401
from agxcave.agxenvs.mdp.actions.actions_cfg import TaskSpacePoseActionCfg
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxenvs.realtime_wrapper import optional_realtime_wrapper
from agxcave.cli.argparse_helper import add_realtime_arg, realtime_from_args


logger = logging.getLogger(__name__)


def log_episode_summary(step_count: int, total_reward: float, info: dict) -> None:
    """Log episode completion and task termination metadata."""
    extras = info["extras"]
    teleop_terminated = info.get("teleop_terminate_episode", False)
    if info["action_source"] == "none":
        # Stepping the environment without an action does not evaluate termination conditions. We can therefore only
        # report teleoperation metrics.
        reasons = []
        outcome = "teleoperation" if teleop_terminated else "unknown"
    else:
        reasons = [k for k, v in extras.items() if k.startswith("Episode_Termination") and v == 1]
        outcome = extras.get("termination_reason", "unknown")
    logger.info(
        "Episode complete: %d steps, reward: %.2f, termination : %s due to : %s",
        step_count,
        total_reward,
        outcome,
        reasons,
    )
    if teleop_terminated:
        logger.info("Episode terminated by teleoperation")


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description="AGXCave Teleoperation Agent")
    parser.add_argument("--task", required=True, help="AGX task name (e.g., agxcave/Rock-Capturing-Vision-v0)")
    parser.add_argument(
        "--device",
        choices=["keyboard", "joystick"],
        default="joystick",
        help="Teleoperation device type",
    )
    parser.add_argument("--num-episodes", type=int, default=3, help="Number of episodes")
    parser.add_argument(
        "--show-transitions",
        action="store_true",
        help="Overlay rewards, actions, and observations to screen",
    )
    parser.add_argument("--video", action="store_true", default=False, help="Record video during evaluation")
    parser.add_argument("--video-dir", type=str, default="teleoperation_runs/video", help="Directory to save videos")
    add_realtime_arg(parser)
    parser.add_argument(
        "--tilt-frame",
        choices=["ee", "base", "heading"],
        default=None,
        help="Axes of a task-space pose action's rot_x/rot_y: the end effector's, the robot base's, or the base's "
        "turned with the first joint (the way the robot faces). Default: the task's.",
    )
    parser.add_argument("agx_args", nargs=argparse.REMAINDER, help="Additional AGX arguments (e.g., -- --useShadows)")

    args = parser.parse_args()

    # Setup video recording if requested
    agx_args = list(args.agx_args) if args.agx_args else []

    if args.video:
        video_dir = args.video_dir
        os.makedirs(video_dir, exist_ok=True)
        video_path = os.path.join(video_dir, "output")

        if "--captureVideo" not in agx_args:
            agx_args.extend(["--captureVideo", "1"])
        if "--videoName" not in agx_args:
            agx_args.extend(["--videoName", video_path])

    # Create environment configuration
    cfg = parse_env_cfg(args.task, device="cpu", headless=False)

    # Load teleoperation config from registry
    task_spec = gym.spec(args.task)
    teleop_entry_point = task_spec.kwargs.get("teleoperation_cfg_entry_point")
    if not teleop_entry_point:
        raise RuntimeError(f"No teleoperation config for task: {args.task}")

    teleop_module = importlib.import_module(teleop_entry_point)
    if not hasattr(teleop_module, "create_env_cfg_with_teleoperation"):
        raise RuntimeError("Teleoperation module missing create_env_cfg_with_teleoperation")

    cfg = teleop_module.create_env_cfg_with_teleoperation(cfg, args.device, args.show_transitions)
    if args.tilt_frame is not None:
        pose_actions = [term for term in vars(cfg.actions).values() if isinstance(term, TaskSpacePoseActionCfg)]
        if not pose_actions:
            raise SystemExit(f"--tilt-frame: {args.task} has no task-space pose action")
        for pose_action in pose_actions:
            pose_action.tilt_frame = args.tilt_frame
            pose_action.__post_init__()
    logger.info(f"Teleoperation enabled: {args.device}")

    env = gym.make(args.task, cfg=cfg, agx_args=agx_args)
    real_time = realtime_from_args(args)
    env = optional_realtime_wrapper(env, real_time=bool(real_time), real_time_factor=real_time or 1.0)

    # Run episodes
    for episode in range(args.num_episodes):
        logger.info(f"Episode {episode + 1}/{args.num_episodes}")
        obs, info = env.reset()

        step_count = 0
        total_reward = 0.0
        done = False

        while not done:
            obs, reward, terminated, truncated, info = env.step(None)
            done = terminated or truncated
            step_count += 1
            total_reward += float(reward)

        log_episode_summary(step_count, total_reward, info)

    logger.info("Teleoperation session complete")
    env.close()


if __name__ == "__main__":
    main()
