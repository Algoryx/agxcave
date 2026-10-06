"""Run a LeRobot policy synchronously in an AGXCave environment."""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import build_inference_frame

import agxcave.agxtasks  # noqa: F401 - register tasks
from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig
from agxcave.agxrl.lerobot.cli_args import parse_lerobot_args
from agxcave.agxrl.lerobot.run_utils import resolve_hydra_config_path, resolve_pretrained_path

log = logging.getLogger("play_lerobot")


def add_play_args(p) -> None:
    p.add_argument("--task-prompt", default="", help="Language instruction for language-conditioned policies")
    p.add_argument(
        "--task",
        default=None,
        help="AGXCave task to run. Defaults to the dataset metadata 'robot_type'.",
    )
    p.add_argument("--run-dir", type=Path, default=None, help="Training run directory containing train/ and .hydra/.")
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
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--max-steps", type=int, default=None, help="Max number of steps per episode. Defaults to task config."
    )
    p.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Num executed actions before quering the policy for next action chunk. Defaults to checkpoint settings.",
    )
    p.add_argument("--num-episodes", type=int, default=10)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    p.add_argument("--video", action="store_true", default=False, help="Record video during evaluation.")


def get_device(force: str | None) -> torch.device:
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
args_cli = parse_lerobot_args(parser)

run_dir = args_cli.run_dir
if run_dir is not None:
    config_path, config_name, config_file = resolve_hydra_config_path(args_cli.run_dir)
    log.info("Resolved training config: %s", config_file)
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
    log.warning(
        "This script is deprecated. Use `uv run agxcave play lerobot <task-id> <path-to-pretrained_model>` instead."
    )

    device = get_device(cfg.get("device"))
    log.info("Using device: %s", device)

    pretrained_path = resolve_pretrained_path(
        run_dir=args_cli.run_dir,
        checkpoint=args_cli.checkpoint,
        model_path=args_cli.model_path,
    )
    log.info("Loading policy from: %s", pretrained_path)

    video_path = None
    if args_cli.video:
        model_dir = pretrained_path.parent.absolute()
        video_dir = os.path.join(model_dir, "video")
        os.makedirs(video_dir, exist_ok=True)
        video_name = args_cli.task_prompt.replace(" ", "_").replace("/", "_")
        video_path = os.path.join(video_dir, f"{video_name}_{int(time.time())}")

    dataset_root = cfg.dataset_root
    dataset_id = cfg.dataset_id
    policy_type = cfg.policy.type

    ds_root = Path(dataset_root) / Path(dataset_id)
    meta = LeRobotDatasetMetadata(repo_id=dataset_id, root=str(ds_root))
    robot_type = args_cli.task if args_cli.task is not None else meta.info.get("robot_type")
    if not isinstance(robot_type, str):
        raise TypeError("Task must be provided with --task or stored as string metadata field 'robot_type'.")
    policy_cli_overrides = [f"--device={device.type}"]
    if args_cli.n_action_steps is not None:
        policy_cli_overrides.append(f"--n_action_steps={args_cli.n_action_steps}")
    policy_type = "groot" if policy_type == "gr00t" else policy_type

    policy_class = get_policy_class(policy_type)
    policy = policy_class.from_pretrained(pretrained_path, cli_overrides=policy_cli_overrides)
    device_override = {"device": device.type}
    dataset_stats = (
        {
            feature: {name: torch.as_tensor(value) for name, value in stats.items()}
            for feature, stats in meta.stats.items()
        }
        if meta.stats is not None
        else None
    )
    preproc, postproc = make_pre_post_processors(
        policy.config,
        pretrained_path=str(pretrained_path),
        dataset_stats=dataset_stats,
        preprocessor_overrides={"device_processor": device_override},
        postprocessor_overrides={"device_processor": device_override},
    )

    robot = AgxCaveRobot(
        AgxCaveRobotConfig(
            id=dataset_id.replace("/", "_"),
            task=robot_type,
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
            if ep > 0:
                robot.reset(seed=args_cli.seed + ep)
            policy.reset()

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
