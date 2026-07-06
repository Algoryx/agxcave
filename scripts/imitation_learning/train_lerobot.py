from dataclasses import fields
from pathlib import Path
import logging
import shutil
import time
import torch

from omegaconf import OmegaConf
import hydra

from lerobot.configs import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.utils.feature_utils import dataset_to_policy_features
from lerobot.utils.sample_weighting import SampleWeightingConfig
from lerobot.policies.factory import make_policy_config
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.default import DatasetConfig, PeftConfig, EvalConfig, WandBConfig
from lerobot.scripts.lerobot_train import train
from lerobot.optim import OptimizerConfig, LRSchedulerConfig
from lerobot.transforms import ImageTransformConfig, ImageTransformsConfig


logger = logging.getLogger(__name__)

WRAPPER_CONFIG_KEYS = {
    "output_dir",
    "on_exist",
    "device",
    "log_level",
    "dataset_root",
    "dataset_id",
}


def make_default_output_dir(policy_type: str, dataset_id: str) -> Path:
    timestamp = time.strftime("%Y-%m-%d-%H-%M-%S")
    return Path("outputs") / policy_type / dataset_id / timestamp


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

    data = OmegaConf.to_container(cfg, resolve=True)
    assert type(data) is dict
    optimizer_type = data.pop("type", data.pop("optimizer", None))

    if optimizer_type in (None, "policy"):
        return None

    optimizer_cls = OptimizerConfig.get_choice_class(optimizer_type)
    return optimizer_cls(**data)  # type: ignore


def make_lerobot_scheduler_config(cfg) -> LRSchedulerConfig | None:
    if cfg is None:
        return None

    data = OmegaConf.to_container(cfg, resolve=True)
    assert type(data) is dict

    scheduler_type = data.pop("type", data.pop("scheduler", None))
    if scheduler_type in (None, "policy"):
        return None

    scheduler_cls = LRSchedulerConfig.get_choice_class(scheduler_type)
    return scheduler_cls(**data)  # type: ignore


def make_lerobot_image_transforms_config(cfg) -> ImageTransformsConfig:
    if cfg is None:
        return ImageTransformsConfig()

    data = OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else dict(cfg)
    assert type(data) is dict

    if "tfs" in data and data["tfs"] is not None:
        tfs = data["tfs"]
        assert type(tfs) is dict
        data["tfs"] = {
            name: transform_cfg
            if isinstance(transform_cfg, ImageTransformConfig)
            else ImageTransformConfig(**transform_cfg)
            for name, transform_cfg in tfs.items()
        }

    return ImageTransformsConfig(**data)  # type: ignore


def make_lerobot_dataset_config(cfg, dataset_id, dataset_root) -> DatasetConfig:
    if cfg is None:
        return DatasetConfig(dataset_id, str(dataset_root))

    data = OmegaConf.to_container(cfg, resolve=True)
    assert type(data) is dict

    image_transforms_config = data.pop("image_transforms", None)
    image_transforms = make_lerobot_image_transforms_config(image_transforms_config)

    data.pop("repo_id", None)
    data.pop("root", None)

    return DatasetConfig(
        dataset_id,
        str(dataset_root),
        image_transforms=image_transforms,
        **data,  # type: ignore
    )


def make_lerobot_policy_features(cfg, features: dict[str, PolicyFeature]) -> dict[str, PolicyFeature]:
    if cfg is None:
        return features

    data = OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else cfg
    if isinstance(data, str):
        data = data.split()

    if not isinstance(data, list):
        raise ValueError("Policy features must be given as a list of feature names.")

    return {name: features[name] for name in data}



def make_lerobot_policy_config(cfg, input_features, output_features, device) -> PreTrainedConfig:
    data = OmegaConf.to_container(cfg, resolve=True)
    assert type(data) is dict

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
    return make_policy_config(
        policy_type=policy_type,
        input_features=input_features,
        output_features=output_features,
        device=device.type,
        **data,  # type: ignore
    )


def make_lerobot_train_pipeline_config(cfg) -> tuple[TrainPipelineConfig, Path]:
    # Device
    device = torch.device(cfg.device) if cfg.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Resolve dataset path like from the collection: <dataset_root><repo_id>
    ds_root = Path(cfg.dataset_root) / Path(cfg.dataset_id)

    # This specifies the inputs the model will be expecting and the outputs it will produce.
    # Technically not needed since train can infer from dataset,
    # but leaving for now if we want to specify actions here later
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

    if cfg.get("output_dir", None) is not None:
        output_dir = Path(cfg.output_dir)
    else:
        output_dir = make_default_output_dir(policy_cfg.type, cfg.dataset_id)
    exists = output_dir.exists()
    if exists and cfg.on_exist == "error":
        raise ValueError(f"{output_dir} already exists. Choose another output_dir or set on_exist.")
    if exists and cfg.on_exist == "overwrite":
        shutil.rmtree(output_dir)
    resume = True if cfg.on_exist == "resume" else False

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
        "peft": PeftConfig(**cfg.peft) if cfg.get("peft") else None,
        "eval": EvalConfig(**(cfg.get("eval") or {})),
        "wandb": WandBConfig(**(cfg.get("wandb") or {})),
        "sample_weighting": SampleWeightingConfig(**cfg.sample_weighting) if cfg.get("sample_weighting") else None,
    }

    train_pipeline_config_names = {field.name for field in fields(TrainPipelineConfig) if field.init}
    cfg_data = OmegaConf.to_container(cfg, resolve=True)
    assert type(cfg_data) is dict
    excluded_keys = WRAPPER_CONFIG_KEYS | set(explicit_kwargs)
    train_pipeline_kwargs = {
        key: value for key, value in cfg_data.items() if key in train_pipeline_config_names and key not in excluded_keys
    }

    kwargs = {**train_pipeline_kwargs, **explicit_kwargs}

    return TrainPipelineConfig(**kwargs), output_dir


@hydra.main(version_base=None, config_path="policy_configs")
def main(cfg) -> None:
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper()),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    train_pipeline_config, output_directory = make_lerobot_train_pipeline_config(cfg)

    train(train_pipeline_config)
    logger.info("Training complete; model saved to %s", output_directory)


if __name__ == "__main__":
    main()
