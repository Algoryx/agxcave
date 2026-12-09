"""Utilities for resolving LeRobot training run artifacts."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from agxcave.agxrl.hydra_utils import training_output_defaults
from agxcave.agxrl.training_paths import task_output_path


@contextmanager
def training_hydra_output() -> Iterator[None]:
    """Supply LeRobot task/run/sweep defaults without importing AGX."""
    OmegaConf.register_new_resolver("agxcave_dataset_task", resolve_dataset_task, replace=True)
    OmegaConf.register_new_resolver("agxcave_task_path", task_output_path, replace=True)
    root = "agxcave_outputs/lerobot/${policy.type}/${agxcave_task_path:${task}}"
    run_id = "${now:%Y-%m-%d_%H-%M-%S_%f}"
    with training_output_defaults(
        "agxcave_lerobot",
        "${run_dir}",
        "${sweep_dir}",
        application_defaults={
            "task": "${agxcave_dataset_task:${dataset_root},${dataset_id}}",
            "run_dir": f"{root}/{run_id}",
            "sweep_dir": f"{root}/sweeps/{run_id}",
        },
        output_validator="agxcave.agxrl.lerobot.run_utils.validate_training_output",
    ):
        yield


def validate_training_output(config: DictConfig, run_dir: Path) -> bool:
    """Reject collisions and return whether overwrite or resume permits reuse."""
    if config.get("resume_from") or config.get("on_exist", "error") == "overwrite":
        return True
    output = run_dir / "train"
    if output.exists():
        raise ValueError(f"{output} already exists. Choose another run_dir or set 'on_exist: overwrite' to replace it.")
    return False


def resolve_dataset_task(dataset_root: str, dataset_id: str) -> str:
    """Read the task recorded by AGX Cave collection without loading AGX or data."""
    info_path = Path(to_absolute_path(dataset_root)) / dataset_id / "meta" / "info.json"
    try:
        with info_path.open(encoding="utf-8") as handle:
            info: object = json.load(handle)
    except FileNotFoundError as error:
        raise ValueError(
            f"Cannot infer the training task: dataset metadata was not found at {info_path}. "
            "Set task=<task-id> explicitly, for example task=agxcave/Lift-Cube-Franka-v0."
        ) from error
    task: object = info.get("robot_type") if isinstance(info, dict) else None
    if not isinstance(task, str) or not re.search(r"-v\d+$", task):
        raise ValueError(
            f"Dataset metadata at {info_path} does not identify a versioned task in robot_type. "
            "Set task=<task-id> explicitly."
        )
    task_id = task.rsplit(":", 1)[-1]
    task_output_path(task_id)
    return task_id


def resolve_pretrained_path(
    *,
    run_dir: Path | None,
    checkpoint: str,
    model_path: Path | None = None,
) -> Path:
    """Resolve a LeRobot pretrained model directory from CLI-style inputs."""
    if run_dir is not None and model_path is not None:
        raise ValueError("Use either --run_dir or --model_path, not both.")
    if run_dir is None and model_path is None:
        raise ValueError("Pass either --run_dir or --model_path.")

    if model_path is not None:
        resolved_path = model_path
    else:
        assert run_dir is not None
        resolved_path = run_dir / "train" / "checkpoints" / checkpoint / "pretrained_model"

    if not resolved_path.is_dir():
        raise FileNotFoundError(f"Could not find LeRobot pretrained model directory: {resolved_path}")

    return resolved_path


def resolve_hydra_config_path(run_dir: Path) -> tuple[str, str, Path]:
    """Resolve the Hydra config saved next to an AGX Cave LeRobot training run."""
    config_path = run_dir / ".hydra"
    config_name = "config"
    config_file = config_path / f"{config_name}.yaml"
    if not config_file.is_file():
        raise FileNotFoundError(f"Could not find Hydra config: {config_path}")
    config_path = config_path.resolve()
    return str(config_path), config_name, config_file
