from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase

if TYPE_CHECKING:
    from agxcave.agxenvs.managers.manager_term_cfg import CommandTermCfg


class CommandTerm(ManagerTermBase):
    """Samples a command vector once per episode and keeps simple, optional metrics."""

    def __init__(self, cfg: CommandTermCfg, env: ManagerBasedEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        super().__init__(cfg, env)
        """
        Parameters
        ----------
        cfg           : OneShotCommandCfg
            Sampling ranges and dimension.
        get_state_fn  : callable | None
            Function returning the *current* value that the command tries to track.
            Signature → `np.ndarray(shape=(dim,))`.
            Leave ``None`` if you don’t need metrics.
        metric_fn     : callable | None
            Function to turn *(command, state)* into a scalar error metric.
            Defaults to L1‐norm if ``None`` **and** ``get_state_fn`` provided.
        """
        self.metrics = dict()

        # make sure we start with a valid sample
        self._resample()

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #
    def reset(self):
        """Call once per episode to draw a new target."""
        # add logging metrics
        extras = {}
        for metric_name, metric_value in self.metrics.items():
            # compute the mean metric value
            extras[metric_name] = torch.mean(metric_value).item()
            # reset the metric value
            metric_value = 0.0
        self._resample()

    def update_metrics(self):
        """Call every physics step **after** simulation to refresh `self.error`."""
        if self.get_state is None:
            return
        state = self.get_state()
        self.error = float(self.metric_fn(self.command, state))

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _resample(self):
        """Uniformly sample each element within its range."""
        raise NotImplementedError
