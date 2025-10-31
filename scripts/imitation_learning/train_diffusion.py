from pathlib import Path
import logging
import argparse

import torch

from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors


logger = logging.getLogger(__name__)


def make_delta_timestamps(delta_indices: list[int] | None, fps: int) -> list[float]:
    if delta_indices is None:
        return [0]

    return [i / fps for i in delta_indices]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a DiffusionPolicy on a LeRobot dataset")
    p.add_argument(
        "--dataset_id", required=True, help="Dataset repo_id, e.g. 'agx/human_trenching_vision_0'"
    )
    p.add_argument(
        "--dataset_root",
        type=Path,
        default=Path("datasets"),
        help="Base directory where datasets are stored",
    )
    p.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/lerobot/diffusion"),
        help="Where to save checkpoints and processors",
    )
    p.add_argument(
        "--device",
        default=None,
        choices=[None, "cpu", "cuda"],
        help="Override device; default picks 'cuda' if available",
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--steps", type=int, default=10, help="Number of training steps")
    p.add_argument("--log_freq", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--log_level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    output_directory = args.output_dir
    output_directory.mkdir(parents=True, exist_ok=True)

    # Device
    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    # Resolve dataset path like from the collection: <dataset_root><repo_id>
    ds_root = args.dataset_root / Path(args.dataset_id)

    # This specifies the inputs the model will be expecting and the outputs it will produce
    metadata = LeRobotDatasetMetadata(repo_id=args.dataset_id, root=str(ds_root))
    features = dataset_to_policy_features(metadata.features)
    output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {key: ft for key, ft in features.items() if key not in output_features}

    # config and policy
    cfg = DiffusionConfig(input_features=input_features, output_features=output_features)
    policy = DiffusionPolicy(cfg)
    policy.train()
    policy.to(device)

    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=metadata.stats)

    # define action chunks and observation history
    delta_timestamps = {
        "observation.state": make_delta_timestamps(cfg.observation_delta_indices, metadata.fps),
        "action": make_delta_timestamps(cfg.action_delta_indices, metadata.fps),
    }
    # add image features if they are present
    delta_timestamps |= {
        k: make_delta_timestamps(cfg.observation_delta_indices, metadata.fps)
        for k in cfg.image_features
    }

    # Instantiate the dataset
    dataset = LeRobotDataset(
        repo_id=args.dataset_id, root=str(ds_root), delta_timestamps=delta_timestamps
    )

    # Create the optimizer and dataloader for offline training
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        num_workers=args.num_workers
    )

    optimizer = cfg.get_optimizer_preset().build(policy.parameters())

    # Run training loop
    step = 0
    done = False
    while not done:
        for batch in dataloader:
            batch = preprocessor(batch)
            loss, _ = policy.forward(batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if step % args.log_freq == 0:
                logger.info(f"step: {step} loss: {loss.item():.3f}")
            step += 1
            if step >= args.steps:
                done = True
                break

    # Save the policy checkpoint, alongside the pre/post processors
    policy.save_pretrained(output_directory)
    preprocessor.save_pretrained(output_directory)
    postprocessor.save_pretrained(output_directory)
    logger.info(f"Saved to: {output_directory}")

    # # Save all assets to the Hub
    # policy.push_to_hub(f"args.repo_id")
    # preprocessor.push_to_hub(f"args.repo_id")
    # postprocessor.push_to_hub(f"args.repo_id")


if __name__ == "__main__":
    main()
