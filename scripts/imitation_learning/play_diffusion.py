# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import torch
import gymnasium as gym

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.utils import build_inference_frame  # , make_robot_action

import agxcave.agxtasks  # registers tasks
from agxcave.agxrl.lerobot.dataset_utils import prepare_obs_for_lerobot
from agxcave.agxenvs.utils.parse_cfg import parse_env_cfg


log = logging.getLogger("eval_diffusion")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a DiffusionPolicy in an environment.")
    p.add_argument(
        "--task", required=True, help="Gym environment (e.g., AgxCave-Trenching-Vision-Easy-v0)"
    )
    p.add_argument("--dataset_id", required=True, help="Dataset repo_id used for training")
    p.add_argument(
        "--dataset_root",
        type=Path,
        default=Path("datasets"),
        help="Base dir where datasets are stored",
    )
    p.add_argument(
        "--ckpt_dir",
        type=Path,
        default=Path("outputs/lerobot/diffusion"),
        help="Folder with config.json/model.safetensors/processors",
    )
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
        help="Force device; default picks CUDA if available",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=2000)
    p.add_argument("--num_episodes", type=int, default=1, help="Number of episodes to evaluate")
    p.add_argument(
        "--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    )
    p.add_argument("agx_args", nargs=argparse.REMAINDER, help="Args after '--' are passed to AGX")

    return p.parse_args()


def get_device(force: Optional[str]) -> torch.device:
    if force:
        return torch.device(force)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    device = get_device(args.device)
    log.info("Using device: %s", device)

    # Load dataset metadata: schema/fps/feature names
    ds_root = args.dataset_root / Path(args.dataset_id)
    meta = LeRobotDatasetMetadata(repo_id=args.dataset_id, root=str(ds_root))
    robot_type = meta.info.get("robot_type")

    ckpt_dir = args.ckpt_dir
    model = DiffusionPolicy.from_pretrained(ckpt_dir)

    preproc, postproc = make_pre_post_processors(
        model.config, pretrained_path=ckpt_dir, dataset_stats=meta.stats
    )

    # create AGXCave env on CPU
    log.info("Creating environment: %s", args.task)
    env_cfg = parse_env_cfg(args.task, device="cpu", headless=False, render_mode="human")
    env = gym.make(args.task, cfg=env_cfg, agx_args=args.agx_args)
    env_task = getattr(env.unwrapped, "task", None)

    #  Control loop
    for ep in range(args.num_episodes):
        obs, info = env.reset(seed=args.seed + ep)
        step = 0
        done = False
        truncated = False

        # Inference-only cuts overhead
        with torch.inference_mode():
            while not (done or truncated):
                # remove nested dicts
                lerobot_obs = prepare_obs_for_lerobot(obs, meta.features)

                frame = build_inference_frame(
                    observation=lerobot_obs,
                    device=device,
                    ds_features=meta.features,
                    task=env_task,
                    robot_type=robot_type,
                )

                model_input = preproc(frame)

                action = model.select_action(model_input)
                action = postproc(action)

                obs, reward, done, truncated, info = env.step(action)
                step += 1

                if step >= args.max_steps:
                    log.info("Reached max_steps=%d, stopping.", args.max_steps)
                    break

    env.close()
    log.info("Evaluation finished after %d steps.", step)


if __name__ == "__main__":
    main()
