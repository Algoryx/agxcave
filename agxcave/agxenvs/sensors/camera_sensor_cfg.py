# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from agxcave.agxenvs.utils.configclass import configclass

from dataclasses import MISSING
from typing import TYPE_CHECKING

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.sensors import CameraSensor
from agxcave.agxenvs.sensors import SensorCfg

@configclass
class CameraSensorCfg(SensorCfg):
    class_type: type = CameraSensor
    width: int = 640
    height: int = 480
    eye: tuple = (1.0, 0.0, 0.5) 
    center: tuple = (0.0, 0.0, 0.5)
    up: tuple = (0.0, 0.0, 1.0)
    fovy: float = 64.0
    near: float = 0.1
    far: float = 1000.0
    depth_camera: bool = False
