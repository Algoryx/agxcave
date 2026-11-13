from types import SimpleNamespace
from typing import cast

import numpy as np
import torch

from agxcave.agxtasks.locomotion.mdp.commands.velocity_command import UniformVelocityCommand
from agxcave.agxtasks.locomotion.mdp.commands.velocity_command_cfg import UniformVelocityCommandCfg
from agxcave.agxenvs import ManagerBasedEnv


def test_non_curriculum_velocity_command_samples_and_resamples(monkeypatch):
    """Disabling range progression must not turn locomotion into standing."""
    samples = iter((0.3, 0.4, 0.5, 0.0, 0.6, 0.7, 0.8, 0.0))
    monkeypatch.setattr(np.random, "uniform", lambda *_: next(samples))

    env = SimpleNamespace(scene=SimpleNamespace(articulations={"robot": object()}))
    cfg = UniformVelocityCommandCfg(
        curriculum=False,
        resampling_time_range=(0.0, 0.0),
    )
    term = UniformVelocityCommand(cfg, cast(ManagerBasedEnv, env))

    torch.testing.assert_close(term.command, torch.tensor((0.3, 0.4, 0.5, 0.0)))

    term.compute(dt=0.0)

    torch.testing.assert_close(term.command, torch.tensor((0.6, 0.7, 0.8, 0.0)))
