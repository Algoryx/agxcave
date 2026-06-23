"""
Run a LeRobot policy asynchronously in an AGXCave environment using RobotClient.

Start the policy server first, for example:

    uv run python -m lerobot.async_inference.policy_server --host 127.0.0.1 --port 8080 --fps 60

Then run this client:

    uv run scripts/imitation_learning/play_lerobot_async.py \
        --task agxcave/Lift-Cube-GoFa-Position-Vision-v0 \
        --policy groot \
        --dataset_id agx/teleop_gofa_vision \
        --ckpt_dir outputs/train/my_groot/my_groot/checkpoints/last/pretrained_model \
        --task_prompt "lift cube"
"""

from __future__ import annotations

import argparse
import logging
import threading
from pathlib import Path

from lerobot.async_inference.configs import RobotClientConfig
from lerobot.async_inference.robot_client import RobotClient
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.async_inference.helpers import visualize_action_queue_size

from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobotConfig


logger = logging.getLogger("agxcave_async_lerobot")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a LeRobot policy with async inference in AGXCave.")
    p.add_argument("--task", required=True, help="Task name, e.g. agxcave/Lift-Cube-GoFa-Position-Vision-v0")
    p.add_argument("--policy", choices=["groot", "gr00t", "diffusion"], required=True)
    p.add_argument("--task_prompt", default="", help="Language instruction for language-conditioned policies")
    p.add_argument("--dataset_id", required=True, help="Dataset repo_id used for training")
    p.add_argument("--dataset_root", type=Path, default=Path("datasets"))
    p.add_argument("--ckpt_dir", type=Path, required=True, help="Policy checkpoint/pretrained_model directory")
    p.add_argument("--server_address", default="127.0.0.1:8080")
    p.add_argument("--policy_device", default="cuda")
    p.add_argument("--client_device", default="cpu")
    p.add_argument("--fps", type=int, default=None, help="Control rate. Defaults to dataset fps.")
    p.add_argument("--actions_per_chunk", type=int, default=16)
    p.add_argument(
        "--chunk_size_threshold",
        type=float,
        default=0.5,
        help="Send a new observation when queued actions fall below this fraction of the chunk size.",
    )
    p.add_argument(
        "--aggregate_fn_name",
        default="weighted_average",
        choices=["weighted_average", "latest_only", "average", "conservative"],
    )
    p.add_argument("--debug_visualize_queue_size", action="store_true")
    p.add_argument(
        "--queue_plot_path",
        type=Path,
        default=None,
        help="Optional path to also save the queue-size plot when --debug_visualize_queue_size is set.",
    )
    p.add_argument("--num_episodes", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    p.add_argument("agx_args", nargs=argparse.REMAINDER, help="Args after '--' are passed to AGX")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    ds_root = args.dataset_root / Path(args.dataset_id)
    meta = LeRobotDatasetMetadata(repo_id=args.dataset_id, root=str(ds_root))
    policy_type = "groot" if args.policy == "gr00t" else args.policy

    cfg = RobotClientConfig(
        policy_type=policy_type,
        pretrained_name_or_path=str(args.ckpt_dir),
        robot=AgxCaveRobotConfig(
            id=args.dataset_id.replace("/", "_"),
            task=args.task,
            dataset_id=args.dataset_id,
            dataset_root=str(args.dataset_root),
            seed=args.seed,
            num_episodes=args.num_episodes,
            max_steps=args.max_steps,
            agx_args=args.agx_args,
        ),
        actions_per_chunk=args.actions_per_chunk,
        task=args.task_prompt,
        server_address=args.server_address,
        policy_device=args.policy_device,
        client_device=args.client_device,
        chunk_size_threshold=args.chunk_size_threshold,
        fps=args.fps or meta.fps,
        aggregate_fn_name=args.aggregate_fn_name,
        debug_visualize_queue_size=args.debug_visualize_queue_size,
    )

    client = RobotClient(cfg)
    client.action_chunk_size = cfg.actions_per_chunk
    if not client.start():
        raise RuntimeError(f"Failed to connect to policy server at {args.server_address}")

    action_receiver_thread = threading.Thread(target=client.receive_actions, daemon=True)
    action_receiver_thread.start()

    try:
        client.control_loop(task=args.task_prompt)
    except KeyboardInterrupt:
        logger.info("Interrupted by user; shutting down async client.")
    finally:
        client.stop()
        action_receiver_thread.join(timeout=2)
        if args.debug_visualize_queue_size:
            visualize_action_queue_size(client.action_queue_size, args.queue_plot_path)


if __name__ == "__main__":
    main()
