import logging
import shutil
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
from lerobot.configs.accelerator import AcceleratorConfig
from lerobot.configs.default import DatasetConfig, EvalConfig, PeftConfig, TrackioConfig
from lerobot.configs.parallelism import ParallelismConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.optim import LRSchedulerConfig, OptimizerConfig
from lerobot.optim.ema import EMAConfig
from lerobot.policies.factory import make_policy_config
from lerobot.scripts.lerobot_train import train
from lerobot.transforms import ImageTransformConfig, ImageTransformsConfig
from lerobot.utils.feature_utils import dataset_to_policy_features
from lerobot.utils.sample_weighting import SampleWeightingConfig
from omegaconf import OmegaConf

from agxcave.agxrl.lerobot.run_utils import training_hydra_output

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


def make_lerobot_optimizer_config(cfg) -> OptimizerConfig | None:
    if cfg is None:
        return None

    data = _as_kwargs(OmegaConf.to_container(cfg, resolve=True), "Optimizer configuration")

    optimizer_type = data.pop("type", data.pop("optimizer", None))
    if optimizer_type in (None, "policy"):
        return None
    optimizer_cls = OptimizerConfig.get_choice_class(optimizer_type)
    return optimizer_cls(**data)


def make_lerobot_scheduler_config(cfg) -> LRSchedulerConfig | None:
    if cfg is None:
        return None

    data = _as_kwargs(OmegaConf.to_container(cfg, resolve=True), "Scheduler configuration")

    scheduler_type = data.pop("type", data.pop("scheduler", None))
    if scheduler_type in (None, "policy"):
        return None

    scheduler_cls = LRSchedulerConfig.get_choice_class(scheduler_type)
    return scheduler_cls(**data)


def make_lerobot_image_transforms_config(cfg) -> ImageTransformsConfig:
    if cfg is None:
        return ImageTransformsConfig()

    data = _as_kwargs(
        OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else dict(cfg),
        "Image transform configuration",
    )

    if "tfs" in data and data["tfs"] is not None:
        tfs = data["tfs"]
        data["tfs"] = {
            name: transform_cfg
            if isinstance(transform_cfg, ImageTransformConfig)
            else ImageTransformConfig(**_as_kwargs(transform_cfg, f"Transform {name!r}"))
            for name, transform_cfg in tfs.items()
        }

    return ImageTransformsConfig(**data)


def make_lerobot_dataset_config(cfg, dataset_id, dataset_root) -> DatasetConfig:
    if cfg is None:
        return DatasetConfig(repo_id=dataset_id, root=str(dataset_root))

    data = _as_kwargs(OmegaConf.to_container(cfg, resolve=True), "Dataset configuration")

    image_transforms_config = data.pop("image_transforms", None)
    image_transforms = make_lerobot_image_transforms_config(image_transforms_config)

    data.pop("repo_id", None)
    data.pop("root", None)

    return DatasetConfig(
        repo_id=dataset_id,
        root=str(dataset_root),
        image_transforms=image_transforms,
        **data,
    )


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

    policy_type = data.pop("type")
    if data.get("dtype") is not None:
        # Reuse LeRobot's registered codec for the same names accepted by its CLI.
        data["dtype"] = draccus.decode(torch.dtype, data["dtype"])
    return make_policy_config(
        policy_type=policy_type,
        input_features=input_features,
        output_features=output_features,
        device=device.type,
        **data,
    )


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

    dataset_cfg = make_lerobot_dataset_config(cfg.get("dataset"), cfg.dataset_id, ds_root)

    policy_cfg = make_lerobot_policy_config(cfg.policy, input_features, output_features, device)

    output_dir = resolve_lerobot_output_dir(cfg)
    if output_dir is None:
        raise ValueError("Could not resolve output directory. Launch training through the LeRobot Hydra entry point.")
    on_exist = cfg.get("on_exist", "error")
    exists = output_dir.exists()
    if exists and not resume:
        if on_exist == "overwrite":
            shutil.rmtree(output_dir)
        else:
            raise ValueError(
                f"{output_dir} already exists. Choose another run_dir or set 'on_exist: overwrite' to replace it."
            )

    optimizer_cfg = make_lerobot_optimizer_config(cfg.get("optimizer"))
    if optimizer_cfg is None:
        optimizer_cfg = policy_cfg.get_optimizer_preset()

    scheduler_cfg = make_lerobot_scheduler_config(cfg.get("scheduler"))
    if scheduler_cfg is None:
        scheduler_cfg = policy_cfg.get_scheduler_preset()

    explicit_kwargs = {
        "dataset": dataset_cfg,
        "policy": policy_cfg,
        "output_dir": output_dir,
        "resume": resume,
        "optimizer": optimizer_cfg,
        "scheduler": scheduler_cfg,
        "peft": PeftConfig(**_as_kwargs(cfg.peft, "PEFT configuration")) if cfg.get("peft") else None,
        "eval": EvalConfig(**_as_kwargs(cfg.get("eval") or {}, "Evaluation configuration")),
        "trackio": TrackioConfig(**_as_kwargs(cfg.get("trackio") or {}, "Trackio configuration")),
        # Decode recursively so nested dataclasses, enums, and dtype fields
        # follow the same configuration contract as LeRobot's CLI.
        "parallelism": draccus.decode(
            ParallelismConfig, _as_kwargs(cfg.get("parallelism") or {}, "Parallelism configuration")
        ),
        "accelerator": draccus.decode(
            AcceleratorConfig, _as_kwargs(cfg.get("accelerator") or {}, "Accelerator configuration")
        ),
        "ema": draccus.decode(EMAConfig, _as_kwargs(cfg.ema, "EMA configuration"))
        if cfg.get("ema") is not None
        else None,
        "sample_weighting": (
            SampleWeightingConfig(**_as_kwargs(cfg.sample_weighting, "Sample weighting configuration"))
            if cfg.get("sample_weighting")
            else None
        ),
    }

    train_pipeline_config_names = {field.name for field in fields(TrainPipelineConfig) if field.init}
    excluded_keys = WRAPPER_CONFIG_KEYS | set(explicit_kwargs)
    # Resolve only forwarded fields. Unused default run/sweep paths can require
    # dataset task metadata that an explicit output directory does not need.
    train_pipeline_kwargs = {
        key: OmegaConf.to_container(cfg[key], resolve=True) if OmegaConf.is_config(cfg[key]) else cfg[key]
        for key in train_pipeline_config_names
        if key in cfg and key not in excluded_keys
    }

    kwargs = {**train_pipeline_kwargs, **explicit_kwargs}

    return TrainPipelineConfig(**kwargs), output_dir


@training_hydra_output()
@hydra.main(version_base=None, config_path="../../training_configs/lerobot")
def main(cfg) -> None:
    logging.basicConfig(
        level=getattr(logging, cfg.get("log_level", "INFO").upper()),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    resume = cfg.get("resume_from")

    train_pipeline_config, output_directory = make_lerobot_train_pipeline_config(cfg, bool(resume))

    original_argv = sys.argv.copy()
    try:
        if resume:
            resume_path = Path(to_absolute_path(str(cfg.resume_from)))
            resume_source = str(resume_path) if resume_path.exists() else str(cfg.resume_from)
            sys.argv.extend([f"--config_path={resume_source}", f"--output_dir={output_directory}"])
        train(train_pipeline_config)
    finally:
        sys.argv = original_argv
    logger.info("Training complete; model saved to %s", output_directory)


if __name__ == "__main__":
    main()
