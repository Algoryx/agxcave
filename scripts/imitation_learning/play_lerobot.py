"""Run a LeRobot policy synchronously in an AGXCave environment."""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Optional

import hydra
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import build_inference_frame

import agxcave.agxtasks  # noqa: F401 - register tasks
from agxcave.agxrl.common import get_task_and_clean_args
from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig

log = logging.getLogger("play_lerobot")


def add_play_args(p) -> None:
    p.add_argument("--task_prompt", default="", help="Language instruction for language-conditioned policies")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to the model you want to run.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--max_steps", type=int, default=None, help="Max number of steps per episode. Defaults to task config."
    )
    p.add_argument(
        "--n_action_steps",
        type=int,
        default=None,
        help="Num executed actions before quering the policy for next action chunk. Defaults to checkpoint settings.",
    )
    p.add_argument("--num_episodes", type=int, default=10)
    p.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    p.add_argument("--video", action="store_true", default=False, help="Record video during evaluation.")


def get_device(force: Optional[str]) -> torch.device:
    if force:
        return torch.device(force)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def policy_action_to_robot_action(action: torch.Tensor | np.ndarray, action_names: list[str]) -> dict[str, float]:
    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()

    action = np.asarray(action, dtype=np.float32).reshape(-1)
    return {name: float(action[i]) for i, name in enumerate(action_names)}


parser = argparse.ArgumentParser(description="Evaluate a LeRobot policy synchronously in AGXCave.")
add_play_args(parser)
task_name, original_argv = get_task_and_clean_args()
args_cli, _ = parser.parse_known_args(original_argv[1:])


@hydra.main(version_base=None, config_path="policy_configs")
def main(cfg) -> None:
    logging.basicConfig(
        level=getattr(logging, args_cli.log_level.upper()),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    device = get_device(cfg.get("device"))
    log.info("Using device: %s", device)

    video_path = None
    if args_cli.video:
        model_dir = Path(args_cli.checkpoint).parent.absolute()
        video_dir = os.path.join(model_dir, "video")
        os.makedirs(video_dir, exist_ok=True)
        video_name = args_cli.task_prompt.replace(" ", "_").replace("/", "_")
        video_path = os.path.join(video_dir, f"{video_name}_{int(time.time())}")

    dataset_root = cfg.dataset_root
    dataset_id = cfg.dataset_id
    policy_type = cfg.policy.type

    ds_root = Path(dataset_root) / Path(dataset_id)
    meta = LeRobotDatasetMetadata(repo_id=dataset_id, root=str(ds_root))
    robot_type = meta.info.get("robot_type")
    policy_cli_overrides = [f"--device={device.type}"]
    if args_cli.n_action_steps is not None:
        policy_cli_overrides.append(f"--n_action_steps={args_cli.n_action_steps}")
    policy_type = "groot" if policy_type == "gr00t" else policy_type

    policy_class = get_policy_class(policy_type)
    policy = policy_class.from_pretrained(args_cli.checkpoint, cli_overrides=policy_cli_overrides)
    device_override = {"device": device.type}
    preproc, postproc = make_pre_post_processors(
        policy.config,
        pretrained_path=args_cli.checkpoint,
        dataset_stats=meta.stats,  # type: ignore
        preprocessor_overrides={"device_processor": device_override},
        postprocessor_overrides={"device_processor": device_override},
    )

    robot = AgxCaveRobot(
        AgxCaveRobotConfig(
            id=dataset_id.replace("/", "_"),
            task=cfg.agxcave_task,
            dataset_id=dataset_id,
            dataset_root=dataset_root,
            seed=args_cli.seed,
            max_steps=args_cli.max_steps,
            agx_args=[],
            input_features=cfg.policy.get("input_features", None),
            output_features=cfg.policy.get("output_features", None),
            capture_eval_video=args_cli.video,
            captured_eval_video_path=video_path,
        ),
    )
    robot.connect()

    try:
        for ep in range(args_cli.num_episodes):
            log.info("Episode %d/%d", ep + 1, args_cli.num_episodes)

            step = 0
            done = False
            total_reward = 0.0

            with torch.no_grad():
                while not done:
                    frame = build_inference_frame(
                        observation=robot.get_observation(),
                        device=device,
                        ds_features=robot.features,
                        task=args_cli.task_prompt,
                        robot_type=robot_type,
                    )
                    model_input = preproc(frame)
                    action = policy.select_action(model_input)
                    action = postproc(action)
                    robot.send_action(policy_action_to_robot_action(action, robot.action_names))
                    done = robot.last_terminated or robot.last_truncated
                    step += 1
                    total_reward += float(robot.last_reward)

            info = robot.info
            reasons = [k for k, v in info["extras"].items() if k.startswith("Episode_Termination") and v == 1]
            log.info(
                "Episode complete: %d steps, reward: %.2f, termination due to: %s",
                step,
                total_reward,
                reasons[0].split("/")[-1],
            )
    except KeyboardInterrupt:
        log.info("Episode terminated early.")
    finally:
        robot.disconnect()

    log.info("Evaluation finished.")


if __name__ == "__main__":
    main()
