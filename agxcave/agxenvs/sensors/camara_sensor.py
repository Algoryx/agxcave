# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import TYPE_CHECKING
import agx
from agxPythonModules.sensors.camera_sensors import VirtualCameraSensor
import numpy as np
from agxcave.agxenvs.sensors.sensor import Sensor      # <- base class

if TYPE_CHECKING:
    from agxcave.agxenvs.sensors.camera_sensor_cfg import CameraSensorCfg


class CameraSensor(Sensor):
    cfg: CameraSensorCfg

    # NOTE: __init__ does **not** build the camera anymore.
    def __init__(self, cfg: CameraSensorCfg, sim=None):
        # base class will call _initialize_impl()
        super().__init__(cfg, sim)
        self._image = None

    # ------------------------------------------------------------------ #
    # required override
    # ------------------------------------------------------------------ #
    def _initialize_impl(self):
        """
        Allocate the AGX VirtualCameraSensor. Called automatically from
        Sensor.__init__.
        """
        self.camera = VirtualCameraSensor(
            width  = self.cfg.width,
            height = self.cfg.height,
            eye    = agx.Vec3(*self.cfg.eye),
            center = agx.Vec3(*self.cfg.center),
            up     = agx.Vec3(*self.cfg.up),
            fovy   = self.cfg.fovy,
            near   = self.cfg.near,
            far    = self.cfg.far,
            depth_camera = self.cfg.depth_camera
        )

    # ------------------------------------------------------------------ #
    # optional per-step hook
    # ------------------------------------------------------------------ #
    def update(self, dt: float = 0.0):
        # add pose-tracking logic here if you later attach a follower
        pass

    # ------------------------------------------------------------------ #
    # data accessor
    # ------------------------------------------------------------------ #
    @property
    def data(self):
        # lazy fetch – identical to before
        self._image = self.camera.image          # H×W×3  uint8
        if self._image.size == 0:      # still no frame? return zeros
            self._image = np.zeros((self.cfg.height, self.cfg.width, 3), np.uint8)
        return self._image