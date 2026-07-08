"""Utilities for resolving LeRobot training run artifacts."""

from __future__ import annotations

from pathlib import Path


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
    config_path = run_dir / "hydra" / ".hydra"
    config_name = "config"
    config_file = config_path / f"{config_name}.yaml"
    if not config_file.is_file():
        raise FileNotFoundError(f"Could not find Hydra config: {config_path}")
    config_path = config_path.resolve()
    return str(config_path), config_name, config_file
