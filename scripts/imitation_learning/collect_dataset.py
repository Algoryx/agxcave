# Viktor Wiberg | viktor.wiberg@algoryx.com

# Entry script for collecting a LeRobotDataset using AGXCave enviroments

from __future__ import annotations

import argparse
import logging
import importlib
from typing import get_args
from pathlib import Path
from dataclasses import fields

import gymnasium as gym

from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg
from agxcave.agxrl.lerobot.collectors import LeRobotCollector, ControlMode
from agxcave.agxrl.lerobot.dataset_utils import (
    create_or_open_dataset,
    ensure_output_path,
    get_features_from_env,
    WriteMode
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Collect human demonstration LeRobot dataset from AGX Cave"
    )
    p.add_argument(
        "--task", default="Rock-Capturing-v0", help="Gym environment (e.g., Rock-Capturing-v0)"
    )
    p.add_argument(
        "--dataset_root",
        default=Path("./datasets"),
        help="Base directoy under which the repo_id subpath is created",
    )
    p.add_argument("--dataset_id", required=True, help="repo_id")
    p.add_argument(
        "--device",
        choices=["keyboard", "joystick"],
        default="joystick",
        help="Teleoperation device",
    )
    p.add_argument("--num_episodes", type=int, default=10)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument(
        "--on-exist",
        dest="on_exist",
        choices=get_args(WriteMode),
        default="error",
        help="What to do if <dataset_root>/<dataset_id> already exists.",
    )
    p.add_argument("--robot_type", default="agx_excavator")
    p.add_argument("--task_name", default="excavation_demo")
    p.add_argument("--control", default="human", choices=get_args(ControlMode))
    p.add_argument("--policy", default=None)  # TODO: add loading of policy from path

    # LeRobot related things
    p.add_argument("--image_writer_processes", type=int, default=0)
    p.add_argument("--image_writer_threads", type=int, default=0)
    p.add_argument("--batch_encoding_size", type=int, default=1)

    p.add_argument(
        "--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    )
    p.add_argument("agx_args", nargs=argparse.REMAINDER, help="Args after '--' are passed to AGX")
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )
    logger = logging.getLogger(__name__)

    out_root = ensure_output_path(args.dataset_root, args.dataset_id, on_exist=args.on_exist)

    # Env and features
    env = create_env(args.task, args.device, args.agx_args, args.control)
    features = get_features_from_env(env)
    logger.info("Features: %s", list(features.keys()))

    # Dataset
    dataset = create_or_open_dataset(
        repo_id=args.dataset_id,
        fps=args.fps,
        features=features,
        output_root=out_root,
        robot_type=args.robot_type,
        image_writer_processes=args.image_writer_processes,
        image_writer_threads=args.image_writer_threads,
        batch_encoding_size=args.batch_encoding_size,
        use_videos=True,
        on_exist=args.on_exist,
    )

    # Collect data
    with LeRobotCollector(
        env, dataset, features, task_name=args.task_name, control=args.control, policy=args.policy
    ) as collector:
        saved = collector.collect_many(args.num_episodes)
        logger.info("Collection complete. Episodes saved: %d", saved)
        logger.info("Dataset path: %s", out_root)


# TODO Remove from main and add to some utility file because we do this over and over.
def create_env(task: str, device: str, agx_args: list[str], control: ControlMode) -> gym.Env:
    """
    Create a ManagerBasedEnv with teleoperation enabled (keyboard/joystick).
    Assumes the task registers a teleoperation config entry point.
    """
    logger = logging.getLogger(__name__)
    logger.info("Creating environment: %s", task)
    cfg = parse_env_cfg(task, device="cpu", headless=False, render_mode="human")

    if control == "human":
        teleop_entry = gym.spec(task).kwargs.get("teleoperation_cfg_entry_point")
        if not teleop_entry:
            raise RuntimeError(f"No teleoperation config for task: {task}")

        teleop_mod = importlib.import_module(teleop_entry)
        fn = getattr(teleop_mod, "create_env_cfg_with_teleoperation", None)
        if fn is None:
            raise RuntimeError("Teleoperation module missing 'create_env_cfg_with_teleoperation'")

        cfg = fn(cfg, device)

        # reduce overhead
        cfg.scene.scene_decorator.actions_to_screen = False
        cfg.scene.scene_decorator.observations_to_screen = False
        cfg.scene.scene_decorator.rewards_to_screen = False

        # Let human decide when the episode is done.
        # Remove all terminations except for time out.
        for termination in fields(cfg.terminations):
            name = termination.name
            if name != "max_steps":
                setattr(cfg.terminations, name, None)

    return gym.make(task, cfg=cfg, agx_args=agx_args)


if __name__ == "__main__":
    main()
