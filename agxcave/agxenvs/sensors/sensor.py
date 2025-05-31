# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:                # avoid circular import at runtime
    from .sensor_cfg import SensorCfg


class Sensor:
    """
    Lightweight analogue to AssetBase, but for virtual sensors.
    Sub-classes create the actual AGX sensor (camera, lidar, …)
    inside `_initialize_impl()` and expose data via `.data`.
    """

    cfg: "SensorCfg"             # type hint for subclasses

    def __init__(self, cfg: "SensorCfg", sim=None):
        self.cfg = cfg
        self.sim = sim           # AGX sim handle if the sensor needs it
        self._initialize_impl()  # delegate construction

    # ---------------------------------------------------------------- #
    # mandatory overrides by concrete sensor classes
    # ---------------------------------------------------------------- #

    def _initialize_impl(self):
        """
        Sub-classes must build their AGX sensor here and store any
        handles they need (e.g. `self._sensor = VirtualCameraSensor(...)`).
        """
        raise NotImplementedError

    # optional per-step hook – scene.update(dt) may call this
    def update(self, dt: float = 0.0):
        pass

    # concrete subclasses should expose the latest reading
    # (tensor, ndarray, scalar, …) through this property
    @property
    def data(self):
        raise NotImplementedError
