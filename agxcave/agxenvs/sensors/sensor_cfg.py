from __future__ import annotations

import math

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

from .sensor import Sensor


@configclass
class SensorCfg(ConfigBase):
    """Minimal configuration for a sensor."""

    class_type: type[Sensor] = MISSING

    # TODO: Remove, since this is unused and the docstring is incorrect.
    name: str | None = None
    """Optional symbolic name that lets you refer to this sensor via SceneEntityCfg or env.assets["<name>"]."""

    update_period: float = 0.0
    """Simulation seconds between buffer updates.

    When an update is due, the buffer refreshes on the next data access, or
    during ``update()`` if ``force_recompute=True``.
    Zero makes the buffer due after every physics step.
    """

    def validate(self) -> None:
        if not math.isfinite(self.update_period) or self.update_period < 0.0:
            raise ValueError("Sensor update_period must be finite and non-negative.")
