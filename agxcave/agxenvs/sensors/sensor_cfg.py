from __future__ import annotations

import math

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

from .sensor import Sensor


@configclass
class SensorCfg(ConfigBase):
    """
    Minimal, asset-like configuration for a sensor.

    Extend this in concrete cfgs (e.g. CameraSensorCfg) exactly
    the same way you extend AssetBaseCfg for meshes / robots.
    """

    # Python class that implements the sensor (must inherit Sensor)
    class_type: type[Sensor] = MISSING

    # Optional symbolic name – lets you refer to this sensor via
    # SceneEntityCfg or env.assets["<name>"]
    name: str | None = None

    # Simulation seconds between buffer updates. Buffers refresh lazily on
    # data access unless update(force_recompute=True) is used. Zero marks
    # them outdated after every physics step.
    update_period: float = 0.0

    def validate(self) -> None:
        if not math.isfinite(self.update_period) or self.update_period < 0.0:
            raise ValueError("Sensor update_period must be finite and non-negative.")
