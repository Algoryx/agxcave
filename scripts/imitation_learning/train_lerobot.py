import logging
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, cast

import draccus
import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path

# Must precede lerobot.configs.train to prevent a PyArrow startup crash on Windows.
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata  # isort: skip
from lerobot.configs import PreTrainedConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.scripts.lerobot_train import train
from lerobot.utils import register_third_party_plugins
from lerobot.utils.constants import PRETRAINED_MODEL_DIR
from lerobot.utils.feature_utils import dataset_to_policy_features
from omegaconf import OmegaConf

from agxcave.agxrl.lerobot.run_utils import prepare_training_output, training_hydra_output

logger = logging.getLogger(__name__)

WRAPPER_CONFIG_KEYS = {
    "run_dir",
    "sweep_dir",
    "task",
    "on_exist",
    "device",
    "log_level",
    "dataset_root",
    "dataset_id",
    "resume_from",
}


def _as_kwargs(value: object, name: str) -> dict[str, Any]:
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{name} must be a mapping with string keys.")
    return cast(dict[str, Any], value)


def resolve_lerobot_output_dir(cfg) -> Path | None:
    # If hydra is not loaded, return None.
    try:
        hydra_output_dir = Path(HydraConfig.get().runtime.output_dir)
    except ValueError:
        return None
    return hydra_output_dir / "train"


def prepare_lerobot_output_dir(cfg, resume: bool) -> Path:
    """Resolve the training destination and apply the existing-output policy."""
    output_dir = resolve_lerobot_output_dir(cfg)
    if output_dir is None:
        raise ValueError("Could not resolve output directory. Launch training through the LeRobot Hydra entry point.")
    return prepare_training_output(cfg, output_dir, resume=resume)


def flatten_to_cli_args(data: dict, prefix: str = "") -> list[str]:
    args = []
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, bool):
            value = str(value).lower()
        if isinstance(value, dict):
            args.extend(flatten_to_cli_args(value, full_key))
        elif value is not None and not isinstance(value, list):
            args.append(f"--{full_key}={value}")
    return args


def make_lerobot_policy_features(cfg, features: dict[str, PolicyFeature]) -> dict[str, PolicyFeature]:
    if cfg is None:
        return features

    data = OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else cfg
    if isinstance(data, str):
        data = data.split()

    if not isinstance(data, list):
        raise TypeError("Policy features must be given as a list of feature names.")

    return {name: features[name] for name in data}


def make_lerobot_policy_config(cfg, input_features, output_features, device) -> PreTrainedConfig:
    data = _as_kwargs(OmegaConf.to_container(cfg, resolve=True), "Policy configuration")

    has_custom_input_features = "input_features" in data
    has_custom_output_features = "output_features" in data
    data.pop("input_features", None)
    data.pop("output_features", None)

    policy_path = data.pop("path", None)
    if policy_path is not None:
        data.pop("type", None)
        data.pop("pretrained_path", None)

        policy_cfg = PreTrainedConfig.from_pretrained(
            policy_path,
            cli_overrides=flatten_to_cli_args(data),
        )
        policy_cfg.pretrained_path = Path(policy_path)
        if "device" not in data:
            policy_cfg.device = device.type
        if has_custom_input_features:
            policy_cfg.input_features = input_features
        if has_custom_output_features:
            policy_cfg.output_features = output_features
        return policy_cfg

    data.setdefault("device", device.type)
    data["input_features"] = draccus.encode(input_features)
    data["output_features"] = draccus.encode(output_features)
    return draccus.decode(PreTrainedConfig, data)


def make_lerobot_train_pipeline_config(cfg, resume: bool = False) -> tuple[TrainPipelineConfig, Path]:
    device = torch.device(cfg.device) if cfg.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Resolve dataset path like from the collection: <dataset_root><repo_id>
    ds_root = Path(to_absolute_path(str(cfg.dataset_root))) / cfg.dataset_id

    metadata = LeRobotDatasetMetadata(repo_id=cfg.dataset_id, root=str(ds_root))
    features = dataset_to_policy_features(metadata.features)
    default_output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    default_input_features = {key: ft for key, ft in features.items() if key not in default_output_features}
    input_features = make_lerobot_policy_features(
        cfg.policy.get("input_features", None),
        default_input_features,
    )
    output_features = make_lerobot_policy_features(
        cfg.policy.get("output_features", None),
        default_output_features,
    )

    policy_cfg = make_lerobot_policy_config(cfg.policy, input_features, output_features, device)

    output_dir = prepare_lerobot_output_dir(cfg, resume)

    train_pipeline_config_names = {field.name for field in fields(TrainPipelineConfig) if field.init}
    excluded_keys = WRAPPER_CONFIG_KEYS | {"policy", "dataset", "output_dir", "resume"}
    # Resolve only forwarded fields: unused run paths can depend on task metadata.
    data = {
        key: OmegaConf.to_container(cfg[key], resolve=True) if OmegaConf.is_config(cfg[key]) else cfg[key]
        for key in train_pipeline_config_names
        if key in cfg and key not in excluded_keys
    }
    dataset = _as_kwargs(cfg.get("dataset") or {}, "Dataset configuration")
    if not resume:
        dataset.setdefault("depth_output_unit", "m")
    dataset.update(repo_id=cfg.dataset_id, root=str(ds_root))
    if dataset.get("image_transforms") is None:
        dataset.pop("image_transforms", None)
    data.update(dataset=dataset, output_dir=str(output_dir), resume=resume)

    # Null recipe sections mean upstream defaults; optional empty sections stay disabled.
    for name in ("eval", "trackio", "parallelism", "accelerator"):
        if data.get(name) is None:
            data.pop(name, None)
    for name in ("peft", "sample_weighting"):
        if not data.get(name):
            data.pop(name, None)
    # Decode the complete upstream schema, including nested dataclasses, enums,
    # and choice registries. The checkpoint-aware policy has already been loaded.
    train_cfg = draccus.decode(TrainPipelineConfig, data)
    train_cfg.policy = policy_cfg
    if train_cfg.optimizer is None:
        train_cfg.optimizer = policy_cfg.get_optimizer_preset()
    if train_cfg.scheduler is None:
        train_cfg.scheduler = policy_cfg.get_scheduler_preset()
    return train_cfg, output_dir


def _resolve_resume_source(resume_from: str, output_dir: Path, train_cfg: TrainPipelineConfig) -> str:
    """Resolve the checkpoint source and restore its depth unit for local training."""
    resume_path = Path(to_absolute_path(resume_from))
    if train_cfg.job.is_remote:
        return str(resume_path) if resume_path.exists() else resume_from

    if not resume_path.exists():
        from lerobot.common.train_utils import resolve_resume_checkpoint

        checkpoint = resolve_resume_checkpoint(resume_from, output_dir)
        resume_path = checkpoint / PRETRAINED_MODEL_DIR

    # Passing a built config to train() bypasses LeRobot's checkpoint config loading.
    checkpoint_cfg = TrainPipelineConfig.from_pretrained(str(resume_path))
    train_cfg.dataset.depth_output_unit = checkpoint_cfg.dataset.depth_output_unit
    return str(resume_path)


@training_hydra_output()
@hydra.main(version_base=None, config_path="../../training_configs/lerobot")
def main(cfg) -> None:
    logging.basicConfig(
        level=getattr(logging, cfg.get("log_level", "INFO").upper()),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )
    register_third_party_plugins()

    resume = cfg.get("resume_from")

    train_pipeline_config, output_directory = make_lerobot_train_pipeline_config(cfg, bool(resume))

    original_argv = sys.argv.copy()
    try:
        if resume:
            resume_source = _resolve_resume_source(str(resume), output_directory, train_pipeline_config)
            sys.argv.extend([f"--config_path={resume_source}", f"--output_dir={output_directory}"])
        train(train_pipeline_config)
    finally:
        sys.argv = original_argv
    logger.info("Training complete; model saved to %s", output_directory)


if __name__ == "__main__":
    main()
