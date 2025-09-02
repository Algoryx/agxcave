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
    """
    • If cfg.depth_camera == False  → captures RGB,   returns (H, W, 3)  uint8
    • If cfg.depth_camera == True   → captures depth, returns (H, W)     float32
    """
    cfg: CameraSensorCfg

    # NOTE: __init__ does **not** build the camera anymore.
    def __init__(self, cfg: CameraSensorCfg, sim=None):
        # base class will call _initialize_impl()
        super().__init__(cfg, sim)          # will call _initialize_impl
        self._frame = None                  # numpy cache

    # ------------------------------------------------------------------
    def _initialize_impl(self):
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

    # ------------------------------------------------------------------
    @property
    def data(self) -> np.ndarray:
        """
        Return latest RGB *or* depth frame directly from AGX.
        Shape:
            • RGB   → (H , W , 3)  uint8   in [0,255]
            • depth → (H , W)      float32 (meters)
        """
        img = self.camera.image              # already flipped & contiguous
        if img.size == 0:                    # AGX has not rendered yet
            if self.cfg.depth_camera:
                img = np.zeros((self.cfg.height, self.cfg.width), np.float32)
            else:
                img = np.zeros((self.cfg.height, self.cfg.width, 3), np.uint8)
        self._frame = img
        return self._frame
