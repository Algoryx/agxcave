from pathlib import Path
import logging
import argparse
import shutil
from dataclasses import MISSING, fields, is_dataclass
from typing import Any, get_args, get_origin

import torch
import accelerate

from lerobot.configs import PreTrainedConfig
from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.utils.feature_utils import dataset_to_policy_features
from lerobot.policies.factory import make_policy_config
from lerobot.configs.train import TrainPipelineConfig
from lerobot.configs.default import DatasetConfig, PeftConfig
from lerobot.scripts.lerobot_train import train as lerobot_train
from lerobot.optim import AdamConfig, AdamWConfig, OptimizerConfig, SGDConfig
from lerobot.transforms import ImageTransformsConfig


logger = logging.getLogger(__name__)

POLICY_CONFIG_SKIP_FIELDS = {
    "input_features",
    "output_features",
    "pretrained_path",
    "pretrained_revision",
    "device",
    "push_to_hub",
    "repo_id",
    "private",
    "tags",
    "license",
}


def make_delta_timestamps(delta_indices: list[int] | None, fps: int) -> list[float]:
    if delta_indices is None:
        return [0]

    return [i / fps for i in delta_indices]


def make_optimizer_config(args: argparse.Namespace, preset: OptimizerConfig) -> OptimizerConfig:
    lr = args.optimizer_lr if args.optimizer_lr is not None else preset.lr
    weight_decay = args.weight_decay if args.weight_decay is not None else preset.weight_decay
    grad_clip_norm = args.grad_clip_norm if args.grad_clip_norm is not None else preset.grad_clip_norm

    if args.optimizer == "policy":
        preset.lr = lr
        preset.weight_decay = weight_decay
        preset.grad_clip_norm = grad_clip_norm
        return preset
    if args.optimizer == "adam":
        return AdamConfig(lr=lr, weight_decay=weight_decay, grad_clip_norm=grad_clip_norm)
    if args.optimizer == "adamw":
        return AdamWConfig(lr=lr, weight_decay=weight_decay, grad_clip_norm=grad_clip_norm)
    if args.optimizer == "sgd":
        return SGDConfig(
            lr=lr,
            momentum=args.sgd_momentum,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip_norm,
        )
    raise ValueError(f"Unsupported optimizer: {args.optimizer}")


def parse_peft_modules(value: str | None, *, allow_single_string: bool) -> list[str] | str | None:
    if value is None:
        return None
    modules = [module.strip() for module in value.split(",") if module.strip()]
    if not modules:
        return []
    if allow_single_string and len(modules) == 1:
        return modules[0]
    return modules


def make_peft_config(args: argparse.Namespace) -> PeftConfig | None:
    if not args.peft:
        return None

    return PeftConfig(
        target_modules=parse_peft_modules(args.peft_target_modules, allow_single_string=True),
        full_training_modules=parse_peft_modules(args.peft_full_training_modules, allow_single_string=False),
        method_type=args.peft_method_type,
        init_type=args.peft_init_type,
        r=args.peft_rank,
        lora_alpha=args.peft_lora_alpha,
    )


def parse_episodes(value: str | None) -> list[int] | None:
    if value is None:
        return None
    episodes = [episode.strip() for episode in value.split(",") if episode.strip()]
    if not episodes:
        return []
    return [int(episode) for episode in episodes]


def parse_float_pair(value: str) -> tuple[float, float]:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected two comma-separated floats, e.g. 0.8,1.2")
    return float(parts[0]), float(parts[1])


def set_transform_override(
    cfg: ImageTransformsConfig,
    name: str,
    *,
    weight: float | None = None,
    kwargs: dict | None = None,
) -> None:
    if weight is not None:
        cfg.tfs[name].weight = weight
    if kwargs is not None:
        cfg.tfs[name].kwargs.update(kwargs)


def make_image_transforms_config(args: argparse.Namespace) -> ImageTransformsConfig:
    cfg = ImageTransformsConfig(
        enable=args.image_transforms,
        max_num_transforms=args.image_max_num_transforms,
        random_order=args.image_random_order,
    )
    set_transform_override(
        cfg,
        "brightness",
        weight=args.image_brightness_weight,
        kwargs={"brightness": args.image_brightness} if args.image_brightness is not None else None,
    )
    set_transform_override(
        cfg,
        "contrast",
        weight=args.image_contrast_weight,
        kwargs={"contrast": args.image_contrast} if args.image_contrast is not None else None,
    )
    set_transform_override(
        cfg,
        "saturation",
        weight=args.image_saturation_weight,
        kwargs={"saturation": args.image_saturation} if args.image_saturation is not None else None,
    )
    set_transform_override(
        cfg,
        "hue",
        weight=args.image_hue_weight,
        kwargs={"hue": args.image_hue} if args.image_hue is not None else None,
    )
    set_transform_override(
        cfg,
        "sharpness",
        weight=args.image_sharpness_weight,
        kwargs={"sharpness": args.image_sharpness} if args.image_sharpness is not None else None,
    )
    affine_kwargs = {}
    if args.image_affine_degrees is not None:
        affine_kwargs["degrees"] = args.image_affine_degrees
    if args.image_affine_translate is not None:
        affine_kwargs["translate"] = args.image_affine_translate
    set_transform_override(
        cfg,
        "affine",
        weight=args.image_affine_weight,
        kwargs=affine_kwargs or None,
    )
    return cfg


def make_dataset_config(args: argparse.Namespace, root: Path) -> DatasetConfig:
    kwargs = {
        "repo_id": args.dataset_id,
        "root": str(root),
        "episodes": parse_episodes(args.episodes),
        "image_transforms": make_image_transforms_config(args),
        "revision": args.dataset_revision,
        "use_imagenet_stats": args.use_imagenet_stats,
        "return_uint8": args.return_uint8,
        "streaming": args.streaming,
    }
    if args.video_backend is not None:
        kwargs["video_backend"] = args.video_backend
    return DatasetConfig(**kwargs)


def get_field_default(field) -> Any:
    if field.default is not MISSING:
        return field.default
    if field.default_factory is not MISSING:
        return field.default_factory()
    return None


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def parse_policy_sequence(value: str, item_type: type = str) -> tuple | list:
    items = [item.strip() for item in value.split(",") if item.strip()]
    return [item_type(item) for item in items]


def policy_arg_type(annotation: Any, default: Any) -> type | None:
    if isinstance(default, bool):
        return None
    if isinstance(default, int) and not isinstance(default, bool):
        return int
    if isinstance(default, float):
        return float
    if isinstance(default, str):
        return str

    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in {list, tuple}:
        item_type = args[0] if args and isinstance(args[0], type) else str
        return lambda value: type(default)(parse_policy_sequence(value, item_type))
    if origin is None and annotation in {int, float, str}:
        return annotation
    return None


def add_policy_config_args(parser: argparse.ArgumentParser, policy_type: str | None) -> None:
    if policy_type is None:
        return
    try:
        config_cls = PreTrainedConfig.get_choice_class(policy_type)
    except Exception:
        return
    if not is_dataclass(config_cls):
        return

    group = parser.add_argument_group(f"{policy_type} Policy Arguments")
    for field in fields(config_cls):
        if field.name in POLICY_CONFIG_SKIP_FIELDS:
            continue
        default = get_field_default(field)
        if isinstance(default, dict):
            continue

        option = f"--policy_{field.name}"
        dotted_option = f"--policy.{field.name}"
        dest = f"policy_{field.name}"
        help_text = f"default: {default!r}"
        if isinstance(default, bool):
            group.add_argument(
                option, dotted_option, dest=dest, type=parse_bool, nargs="?", const=True, default=None, help=help_text
            )
            continue

        arg_type = policy_arg_type(field.type, default)
        if arg_type is None:
            continue
        group.add_argument(option, dotted_option, dest=dest, type=arg_type, default=None, help=help_text)


def collect_policy_overrides(args: argparse.Namespace, policy_type: str) -> dict[str, Any]:
    config_cls = PreTrainedConfig.get_choice_class(policy_type)
    overrides = {}
    for field in fields(config_cls):
        dest = f"policy_{field.name}"
        if hasattr(args, dest):
            value = getattr(args, dest)
            if value is not None:
                overrides[field.name] = value
    return overrides


def parse_args() -> argparse.Namespace:
    policy_parser = argparse.ArgumentParser(add_help=False)
    policy_parser.add_argument("--policy", default=None)
    policy_args, _ = policy_parser.parse_known_args()
    policy_type = "groot" if policy_args.policy == "gr00t" else policy_args.policy

    p = argparse.ArgumentParser(description="Train a DiffusionPolicy on a LeRobot dataset")
    p.add_argument("--dataset_id", required=True, help="Dataset repo_id, e.g. 'agx/human_trenching_vision_0'")
    p.add_argument("--policy", required=True, help="LeRobot policy type, e.g. groot, diffusion, act, smolvla")
    p.add_argument(
        "--dataset_root",
        type=Path,
        default=Path("datasets"),
        help="Base directory where datasets are stored",
    )
    p.add_argument(
        "--pretrained_path",
        type=str,
        default=None,
        help="Either the repo ID of a model hosted on the Hub or a path to a directory containing weights saved using `Policy.save_pretrained`. If not provided, the policy is initialized from scratch.",
    )
    p.add_argument(
        "--device",
        default=None,
        choices=[None, "cpu", "cuda"],
        help="Override device; default picks 'cuda' if available",
    )
    p.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])

    dataset_args = p.add_argument_group("Dataset Arguments")
    dataset_args.add_argument(
        "--episodes",
        default=None,
        help="Comma-separated episode indices to train on, e.g. 0,3,4.",
    )
    dataset_args.add_argument(
        "--dataset_revision",
        default=None,
        help="Dataset revision to load.",
    )
    dataset_args.add_argument(
        "--use_imagenet_stats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use ImageNet stats for image normalization.",
    )
    dataset_args.add_argument(
        "--video_backend",
        default=None,
        help="Video decoding backend. Defaults to LeRobot's safe backend.",
    )
    dataset_args.add_argument(
        "--return_uint8",
        action="store_true",
        help="Return video frames as uint8 tensors.",
    )
    dataset_args.add_argument(
        "--streaming",
        action="store_true",
        help="Stream dataset samples instead of loading local files eagerly.",
    )

    image_transform_args = p.add_argument_group("Image Transform Arguments")
    image_transform_args.add_argument(
        "--image_transforms",
        action="store_true",
        help="Enable image transforms during training.",
    )
    image_transform_args.add_argument("--image_max_num_transforms", type=int, default=3)
    image_transform_args.add_argument("--image_random_order", action="store_true")
    image_transform_args.add_argument("--image_brightness", type=parse_float_pair, default=None)
    image_transform_args.add_argument("--image_brightness_weight", type=float, default=None)
    image_transform_args.add_argument("--image_contrast", type=parse_float_pair, default=None)
    image_transform_args.add_argument("--image_contrast_weight", type=float, default=None)
    image_transform_args.add_argument("--image_saturation", type=parse_float_pair, default=None)
    image_transform_args.add_argument("--image_saturation_weight", type=float, default=None)
    image_transform_args.add_argument("--image_hue", type=parse_float_pair, default=None)
    image_transform_args.add_argument("--image_hue_weight", type=float, default=None)
    image_transform_args.add_argument("--image_sharpness", type=parse_float_pair, default=None)
    image_transform_args.add_argument("--image_sharpness_weight", type=float, default=None)
    image_transform_args.add_argument("--image_affine_degrees", type=parse_float_pair, default=None)
    image_transform_args.add_argument("--image_affine_translate", type=parse_float_pair, default=None)
    image_transform_args.add_argument("--image_affine_weight", type=float, default=None)

    train_args = p.add_argument_group("Training Arguments")
    train_args.add_argument(
        "--on-exist",
        dest="on_exist",
        choices=["resume", "overwrite", "error"],
        default="error",
        help="What to do if <output_dir> already exists.",
    )
    train_args.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/lerobot/diffusion"),
        help="Where to save checkpoints and processors",
    )
    train_args.add_argument("--job_name", default=None)
    train_args.add_argument("--batch_size", type=int, default=32)
    train_args.add_argument("--log_freq", type=int, default=1)
    train_args.add_argument("--num_workers", type=int, default=4)
    train_args.add_argument("--prefetch_factor", type=int, default=4)
    train_args.add_argument("--persistent_workers", action=argparse.BooleanOptionalAction, default=True)
    train_args.add_argument("--steps", type=int, default=100_000)
    train_args.add_argument("--eval_freq", type=int, default=20_000)
    train_args.add_argument("--seed", type=int, default=1000)
    train_args.add_argument("--cudnn_deterministic", action="store_true")
    train_args.add_argument("--tolerance_s", type=float, default=1e-4)
    train_args.add_argument("--save_checkpoint", action=argparse.BooleanOptionalAction, default=True)
    train_args.add_argument("--save_freq", type=int, default=20_000)

    optimizer_args = p.add_argument_group("Optimizer arguments")
    optimizer_args.add_argument(
        "--optimizer",
        choices=["policy", "adam", "adamw", "sgd"],
        default="policy",
        help="Optimizer to use. 'policy' uses the LeRobot preset for the selected policy.",
    )
    optimizer_args.add_argument(
        "--optimizer_lr",
        type=float,
        default=None,
        help="Learning rate. Defaults to the selected policy optimizer preset.",
    )
    optimizer_args.add_argument(
        "--weight_decay",
        type=float,
        default=None,
        help="Weight decay. Defaults to the selected policy optimizer preset.",
    )
    optimizer_args.add_argument(
        "--grad_clip_norm",
        type=float,
        default=None,
        help="Gradient clipping norm. Defaults to the selected policy optimizer preset.",
    )
    optimizer_args.add_argument(
        "--sgd_momentum",
        type=float,
        default=0.0,
        help="Momentum to use when --optimizer=sgd.",
    )

    peft_args = p.add_argument_group("PEFT arguments")
    peft_args.add_argument(
        "--peft",
        action="store_true",
        help="Enable parameter-efficient fine-tuning for policies that support it.",
    )
    peft_args.add_argument(
        "--peft_target_modules",
        default=None,
        help="PEFT target modules. Use one regex/name string or a comma-separated list.",
    )
    peft_args.add_argument(
        "--peft_full_training_modules",
        default=None,
        help="Comma-separated module names to fully fine-tune and save with adapter weights. Use '' for none.",
    )
    peft_args.add_argument(
        "--peft_method_type",
        default="LORA",
        help="PEFT method type, e.g. LORA.",
    )
    peft_args.add_argument(
        "--peft_init_type",
        default=None,
        help="Adapter initialization type passed through to PEFT.",
    )
    peft_args.add_argument(
        "--peft_rank",
        type=int,
        default=16,
        help="Adapter rank.",
    )
    peft_args.add_argument(
        "--peft_lora_alpha",
        type=int,
        default=None,
        help="LoRA alpha. If omitted, PEFT/LeRobot defaults are used.",
    )

    accelerator_args = p.add_argument_group("Accelerator arguments")
    accelerator_args.add_argument(
        "--accelerator",
        action="store_true",
        help="Use a custom Accelerate Accelerator; otherwise accelerator args are ignored.",
    )
    accelerator_args.add_argument(
        "--mixed_precision",
        choices=["no", "fp16", "bf16", "fp8"],
        default="no",
        help="Mixed precision mode to use when --accelerator is enabled.",
    )

    add_policy_config_args(p, policy_type)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        force=True,
    )

    output_directory = args.output_dir
    exists = output_directory.exists()
    if exists and args.on_exist == "error":
        raise ValueError(f"{output_directory} already exists. Choose another output_dir or set --on-exist.")
    if exists and args.on_exist == "overwrite":
        shutil.rmtree(output_directory)
    resume = True if args.on_exist == "resume" else False

    # Device
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Resolve dataset path like from the collection: <dataset_root><repo_id>
    ds_root = args.dataset_root / Path(args.dataset_id)

    # This specifies the inputs the model will be expecting and the outputs it will produce
    metadata = LeRobotDatasetMetadata(repo_id=args.dataset_id, root=str(ds_root))
    features = dataset_to_policy_features(metadata.features)
    output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {key: ft for key, ft in features.items() if key not in output_features}

    # config and policy
    policy_type = "groot" if args.policy == "gr00t" else args.policy
    policy_kwargs = collect_policy_overrides(args, policy_type)
    policy_cfg = make_policy_config(
        policy_type=policy_type,
        pretrained_path=args.pretrained_path,
        input_features=input_features,
        output_features=output_features,
        device=device.type,
        push_to_hub=False,
        **policy_kwargs,
    )
    use_policy_training_preset = (
        args.optimizer == "policy"
        and args.optimizer_lr is None
        and args.weight_decay is None
        and args.grad_clip_norm is None
    )
    optimizer_cfg = (
        None if use_policy_training_preset else make_optimizer_config(args, policy_cfg.get_optimizer_preset())
    )
    scheduler_cfg = None if use_policy_training_preset else policy_cfg.get_scheduler_preset()
    peft_cfg = make_peft_config(args)

    logger.info("dataset_id: %s", args.dataset_id)
    train_pipeline_config = TrainPipelineConfig(
        dataset=make_dataset_config(args, ds_root),
        policy=policy_cfg,
        output_dir=output_directory,
        job_name=args.job_name,
        resume=resume,
        batch_size=args.batch_size,
        seed=args.seed,
        cudnn_deterministic=args.cudnn_deterministic,
        steps=args.steps,
        eval_freq=args.eval_freq,
        log_freq=args.log_freq,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=args.persistent_workers,
        tolerance_s=args.tolerance_s,
        save_checkpoint=args.save_checkpoint,
        save_freq=args.save_freq,
        use_policy_training_preset=use_policy_training_preset,
        optimizer=optimizer_cfg,
        scheduler=scheduler_cfg,
        peft=peft_cfg,
    )

    accelerator = accelerate.Accelerator(mixed_precision=args.mixed_precision) if args.accelerator else None

    lerobot_train(train_pipeline_config, accelerator=accelerator)


if __name__ == "__main__":
    main()
