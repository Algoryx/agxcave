# Viktor Wiberg | viktor.wiberg@algoryx.com

# Entry script for collecting a LeRobotDataset using AGXCave enviroments

from __future__ import annotations

import argparse
import logging
from typing import get_args
from pathlib import Path

from agxcave.agxrl.lerobot.collectors import LeRobotCollector, ControlMode
from agxcave.agxrl.lerobot.dataset_utils import (
    create_env,
    create_or_open_dataset,
    ensure_output_path,
    get_features_from_env,
    WriteMode,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Collect a LeRobot dataset from an AGXCave environment")
    p.add_argument(
        "--task",
        default="agxcave/Trenching-Vision-Easy-v0",
        help="Task name (e.g., Rock-Capturing-v0)",
    )
    p.add_argument(
        "--dataset_root",
        default=Path("./datasets"),
        help="Base directoy under which the repo_id subpath is created",
    )
    p.add_argument("--dataset_id", required=True, help="repo_id")
    p.add_argument(
        "--teleop_device",
        choices=["keyboard", "joystick"],
        default="joystick",
        help="Teleoperation device",
    )
    p.add_argument("--num_episodes", type=int, default=10)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--use_videos", action="store_true", help="Save videos in .mp4 format.")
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

    p.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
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
    env = create_env(
        args.task,
        args.control,
        args.teleop_device,
        agx_args=args.agx_args,
        clear_screen_text=True,
        keep_only_max_steps=True,
    )
    image_type = "video" if args.use_videos else "image"
    features = get_features_from_env(env, image_type)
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
        use_videos=args.use_videos,
        on_exist=args.on_exist,
    )

    # Collect data
    with LeRobotCollector(
        env, dataset, features, task_name=args.task_name, control=args.control, policy=args.policy
    ) as collector:
        saved = collector.collect_many(args.num_episodes)
        logger.info("Collection complete. Episodes saved: %d", saved)
        logger.info("Dataset path: %s", out_root)


if __name__ == "__main__":
    main()
