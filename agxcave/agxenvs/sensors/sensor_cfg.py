# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import Type, Any
from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass

@configclass
class SensorCfg:
    """
    Minimal, asset-like configuration for a sensor.

    Extend this in concrete cfgs (e.g. CameraSensorCfg) exactly
    the same way you extend AssetBaseCfg for meshes / robots.
    """
    # Python class that implements the sensor (must inherit Sensor)
    class_type: Type[Any] = MISSING

    # Optional symbolic name – lets you refer to this sensor via
    # SceneEntityCfg or env.assets["<name>"]
    name: str | None = None
