"""Utilities for resolving LeRobot training run artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path

from hydra.utils import to_absolute_path

from agxcave.agxrl.training_paths import task_output_path


def resolve_dataset_task(dataset_root: str, dataset_id: str) -> str:
    """Read the task recorded by AGXCave collection without loading AGX or data."""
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
    return task_output_path(task)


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
    """Resolve the Hydra config saved next to an AGXCave LeRobot training run."""
    config_path = run_dir / ".hydra"
    config_name = "config"
    config_file = config_path / f"{config_name}.yaml"
    if not config_file.is_file():
        raise FileNotFoundError(f"Could not find Hydra config: {config_path}")
    config_path = config_path.resolve()
    return str(config_path), config_name, config_file
