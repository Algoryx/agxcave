from __future__ import annotations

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
