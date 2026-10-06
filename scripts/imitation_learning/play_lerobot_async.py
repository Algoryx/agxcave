"""Run a LeRobot policy asynchronously in an AGXCave environment using RobotClient."""

from __future__ import annotations

import argparse
import logging
import threading
from pathlib import Path
from typing import cast

import hydra
from lerobot.async_inference.configs import RobotClientConfig
from lerobot.async_inference.helpers import visualize_action_queue_size
from lerobot.configs import PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobotConfig
from agxcave.agxrl.lerobot.async_inference import AgxCaveRobotClient
from agxcave.agxrl.lerobot.cli_args import parse_lerobot_args
from agxcave.agxrl.lerobot.run_utils import resolve_hydra_config_path, resolve_pretrained_path

logger = logging.getLogger("agxcave_async_lerobot")


def add_play_args(p) -> None:
    p.add_argument("--task-prompt", default="", help="Language instruction for language-conditioned policies")
    p.add_argument(
        "--task",
        default=None,
        help="AGXCave task to run. Defaults to the dataset metadata 'robot_type'.",
    )
    p.add_argument("--run-dir", type=Path, default=None, help="Training run directory containing train/ and hydra/.")
    p.add_argument(
        "--checkpoint",
        default="last",
        help="Checkpoint name under <run_dir>/train/checkpoints. Defaults to last.",
    )
    p.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Direct path to a LeRobot pretrained_model directory.",
    )
    p.add_argument("--server-address", default="127.0.0.1:8080")
    p.add_argument("--policy-device", default="cuda")
    p.add_argument("--client-device", default="cpu")
    p.add_argument("--fps", type=int, default=None, help="Control rate. Defaults to dataset fps.")
    p.add_argument("--actions-per-chunk", type=int, default=16)
    p.add_argument(
        "--chunk-size-threshold",
        type=float,
        default=0.5,
        help="Send a new observation when queued actions fall below this fraction of the chunk size.",
    )
    p.add_argument(
        "--aggregate-fn-name",
        default="weighted_average",
        choices=["weighted_average", "latest_only", "average", "conservative"],
    )
    p.add_argument("--debug-visualize-queue-size", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--max-steps", type=int, default=None, help="Max number of steps per episode. Defaults to task config."
    )
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])


parser = argparse.ArgumentParser(description="Evaluate a LeRobot policy with async inference in AGXCave.")
add_play_args(parser)
args_cli = parse_lerobot_args(parser)

run_dir = args_cli.run_dir
if run_dir is not None:
    config_path, config_name, config_file = resolve_hydra_config_path(args_cli.run_dir)
    logger.info("Resolved training config: %s", config_file)
else:
    config_path = "../../training_configs/lerobot"
    config_name = None


@hydra.main(version_base=None, config_path=config_path, config_name=config_name)
def main(cfg) -> None:
    logging.basicConfig(
        level=getattr(logging, args_cli.log_level.upper()),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    dataset_root = Path(cfg.dataset_root)
    dataset_id = cfg.dataset_id
    ds_root = dataset_root / Path(dataset_id)
    meta = LeRobotDatasetMetadata(repo_id=dataset_id, root=str(ds_root))
    robot_type = args_cli.task if args_cli.task is not None else meta.info.get("robot_type")
    if not isinstance(robot_type, str):
        raise TypeError("Task must be provided with --task or stored as string metadata field 'robot_type'.")
    policy_type = "groot" if cfg.policy.type == "gr00t" else cfg.policy.type
    pretrained_path = resolve_pretrained_path(
        run_dir=args_cli.run_dir,
        checkpoint=args_cli.checkpoint,
        model_path=args_cli.model_path,
    )
    logger.info("Loading policy from: %s", pretrained_path)

    client_cfg = RobotClientConfig(
        policy_type=policy_type,
        pretrained_name_or_path=str(pretrained_path),
        robot=AgxCaveRobotConfig(
            id=dataset_id.replace("/", "_"),
            task=robot_type,
            dataset_id=dataset_id,
            dataset_root=str(dataset_root),
            seed=args_cli.seed,
            max_steps=args_cli.max_steps,
            input_features=cfg.policy.get("input_features", None),
            output_features=cfg.policy.get("output_features", None),
        ),
        actions_per_chunk=args_cli.actions_per_chunk,
        task=args_cli.task_prompt,
        server_address=args_cli.server_address,
        policy_device=args_cli.policy_device,
        client_device=args_cli.client_device,
        chunk_size_threshold=args_cli.chunk_size_threshold,
        fps=args_cli.fps or meta.fps,
        aggregate_fn_name=args_cli.aggregate_fn_name,
        debug_visualize_queue_size=args_cli.debug_visualize_queue_size,
    )

    client = AgxCaveRobotClient(client_cfg)
    client.policy_config.lerobot_features = cast(
        dict[str, PolicyFeature],
        client.robot.features,
    )
    client.action_chunk_size = client_cfg.actions_per_chunk
    if not client.start():
        raise RuntimeError(f"Failed to connect to policy server at {args_cli.server_address}")

    action_receiver_thread = threading.Thread(target=client.receive_actions, daemon=True)
    action_receiver_thread.start()

    try:
        client.control_loop(task=args_cli.task_prompt)
    except KeyboardInterrupt:
        logger.info("Interrupted by user; shutting down async client.")
    finally:
        client.stop()
        action_receiver_thread.join(timeout=2)
        if args_cli.debug_visualize_queue_size:
            visualize_action_queue_size(client.action_queue_size)


if __name__ == "__main__":
    main()
