"""Run a LeRobot policy synchronously in an AGXCave environment."""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.groot.modeling_groot import GrootPolicy
from lerobot.policies.groot.processor_groot import make_groot_pre_post_processors
from lerobot.policies.utils import build_inference_frame

import agxcave.agxtasks  # noqa: F401 - register tasks
from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot, AgxCaveRobotConfig


log = logging.getLogger("play_lerobot")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a LeRobot policy synchronously in AGXCave.")
    p.add_argument("--task", required=True, help="Task name, e.g. agxcave/Lift-Cube-GoFa-Position-Vision-v0")
    p.add_argument("--policy", choices=["groot", "gr00t", "diffusion"], required=True)
    p.add_argument("--task_prompt", default="", help="Language instruction for language-conditioned policies")
    p.add_argument("--dataset_id", required=True, help="Dataset repo_id used for training")
    p.add_argument("--dataset_root", type=Path, default=Path("datasets"))
    p.add_argument("--ckpt_dir", type=Path, default=Path("outputs/lerobot/diffusion"))
    p.add_argument("--device", choices=["cpu", "cuda"], default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--num_episodes", type=int, default=1)
    p.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    p.add_argument("--video", action="store_true", default=False, help="Record video during evaluation.")
    p.add_argument("agx_args", nargs=argparse.REMAINDER, help="Args after '--' are passed to AGX")
    return p.parse_args()


def get_device(force: Optional[str]) -> torch.device:
    if force:
        return torch.device(force)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def action_tensor_to_robot_action(action: torch.Tensor | np.ndarray, action_names: list[str]) -> dict[str, float]:
    if isinstance(action, torch.Tensor):
        action = action.detach().cpu().numpy()

    action = np.asarray(action, dtype=np.float32).reshape(-1)
    return {name: float(action[i]) for i, name in enumerate(action_names)}


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    device = get_device(args.device)
    log.info("Using device: %s", device)

    agx_args = args.agx_args
    if args.video:
        video_dir = os.path.join("outputs/lerobot_policy_eval", "video")
        os.makedirs(video_dir, exist_ok=True)
        video_name = (args.task_prompt or Path(args.task).name).replace(" ", "_").replace("/", "_")
        video_path = os.path.join(video_dir, f"{video_name}_{int(time.time())}")

        if "--captureVideo" not in agx_args:
            agx_args.extend(["--captureVideo", "1"])
        if "--videoName" not in agx_args:
            agx_args.extend(["--videoName", video_path])

    ds_root = args.dataset_root / Path(args.dataset_id)
    meta = LeRobotDatasetMetadata(repo_id=args.dataset_id, root=str(ds_root))
    robot_type = meta.info.get("robot_type")
    action_names = meta.features["action"]["names"]
    policy_cli_overrides = [f"--device={device.type}"]

    if args.policy.lower() in ("groot", "gr00t"):
        policy = GrootPolicy.from_pretrained(
            pretrained_name_or_path=args.ckpt_dir,
            cli_overrides=policy_cli_overrides,
        )
        preproc, postproc = make_groot_pre_post_processors(policy.config, dataset_stats=meta.stats)
    elif args.policy.lower() == "diffusion":
        policy = DiffusionPolicy.from_pretrained(args.ckpt_dir, cli_overrides=policy_cli_overrides)
        preproc, postproc = make_pre_post_processors(
            policy.config,
            pretrained_path=args.ckpt_dir,
            dataset_stats=meta.stats,
        )
    else:
        raise ValueError("You must choose either groot/gr00t or diffusion policy.")

    robot = AgxCaveRobot(
        AgxCaveRobotConfig(
            id=args.dataset_id.replace("/", "_"),
            task=args.task,
            dataset_id=args.dataset_id,
            dataset_root=str(args.dataset_root),
            seed=args.seed,
            num_episodes=None,
            max_steps=args.max_steps,
            auto_reset=False,
            agx_args=agx_args,
        )
    )
    robot.connect()

    try:
        for ep in range(args.num_episodes):
            log.info("Episode %d/%d", ep + 1, args.num_episodes)
            if ep > 0:
                robot.reset(seed=args.seed + ep)

            step = 0
            done = False
            total_reward = 0.0

            with torch.no_grad():
                while not done:
                    frame = build_inference_frame(
                        observation=robot.get_observation(),
                        device=device,
                        ds_features=meta.features,
                        task=args.task_prompt,
                        robot_type=robot_type,
                    )
                    model_input = preproc(frame)

                    action = policy.select_action(model_input)
                    action = postproc(action)
                    robot.send_action(action_tensor_to_robot_action(action, action_names))

                    done = robot.last_terminated or robot.last_truncated
                    step += 1
                    total_reward += robot.last_reward

            info = robot.info
            reasons = [k for k, v in info["extras"].items() if k.startswith("Episode_Termination") and v == 1]
            outcome = info.get("extras", {}).get("termination_reason", "unknown")
            log.info(
                "Episode complete: %d steps, reward: %.2f, termination: %s due to: %s",
                step,
                total_reward,
                outcome,
                reasons,
            )
    finally:
        robot.disconnect()

    log.info("Evaluation finished.")


if __name__ == "__main__":
    main()
