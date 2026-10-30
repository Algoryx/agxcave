# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Utility functions for SB3 training."""

import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from hydra.core.hydra_config import HydraConfig

from agxcave.agxrl.hydra_utils import training_output_defaults
from agxcave.agxrl.training_paths import task_output_path

_CHECKPOINT_MODEL_PATTERN = re.compile(r"^model_checkpoint_(?P<steps>\d+)_steps\.zip$")


@contextmanager
def training_hydra_output(task_name: str) -> Iterator[None]:
    """Use SB3 output defaults only while composing/running a training command.

    Set Hydra's default output choice rather than adding a CLI override: both
    YAML defaults-list selections and CLI selections must take precedence.
    Restore the original Hydra config so other commands keep their defaults.
    """
    root = "${hydra.runtime.cwd}/agxcave_outputs/sb3/" + task_output_path(task_name) + "/${agent.experiment_name}"
    run_id = "${now:%Y-%m-%d_%H-%M-%S_%f}"
    with training_output_defaults("agxcave_sb3", f"{root}/{run_id}", f"{root}/sweeps/{run_id}"):
        yield


def setup_training_directory() -> str:
    """Use Hydra's absolute run directory and refuse to mix training runs.

    Hydra has already created its metadata and job log when training starts.
    Other existing contents indicate a previous run, whose models and effective
    configuration must not be replaced. The exclusive marker also prevents
    simultaneous trainers from writing to the same destination.
    """
    hydra_cfg = HydraConfig.get()
    run_dir = Path(hydra_cfg.runtime.output_dir)
    metadata = Path(hydra_cfg.output_subdir) if hydra_cfg.output_subdir else None
    metadata_root = metadata.parts[0] if metadata and not metadata.is_absolute() else None
    if any(path.name != metadata_root and path.suffix != ".log" for path in run_dir.iterdir()):
        raise FileExistsError(f"Training directory already contains artifacts: {run_dir}. Choose another destination.")
    with (run_dir / ".agxcave-training").open("x", encoding="utf-8"):
        pass
    return str(run_dir)


def expected_vec_normalize_path(model_path: str) -> str:
    """Return the VecNormalize stats path expected for an SB3 model path."""
    model_dir = os.path.dirname(model_path)
    model_name = os.path.basename(model_path)

    checkpoint_match = _CHECKPOINT_MODEL_PATTERN.match(model_name)
    if checkpoint_match:
        steps = checkpoint_match.group("steps")
        return os.path.join(model_dir, f"vec_normalize_{steps}_steps.pkl")

    return os.path.join(model_dir, "vec_normalize.pkl")


def normalize_obs_enabled(agent_cfg: dict) -> bool:
    """Return whether VecNormalize should be used from the SB3 agent config.

    ``normalize_obs`` is optional for compatibility with existing agent
    configurations. When it is omitted, observation normalization is disabled.
    """
    return bool(agent_cfg and agent_cfg.get("normalize_obs", False))
