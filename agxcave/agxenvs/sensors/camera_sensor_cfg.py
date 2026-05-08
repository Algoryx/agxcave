# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import Literal

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.sensors import SensorCfg
from .camera_sensor import CameraSensor


@configclass
class CameraSensorCfg(SensorCfg):
    class_type: type = CameraSensor
    # Camera parameters
    width: int = 640
    height: int = 480
    fovy: float = 64.0
    near: float = 0.1
    far: float = 1000.0
    depth_camera: bool = False

    origin_type: Literal["world", "body", "observer"] = "world"

    # Camera position relative to the origin
    eye_relative: tuple = (0.0, -0.5, 0.3)  # Camera: behind, side, above
    center_relative: tuple = (0.0, -3.0, -1.0)  # Look: forward/down
    up: tuple = (0.0, 0.0, 1.0)  # Up direction (usually world Z)

    # Frame following parameters
    origin_name: str | None = None  # Name of the rigid body to follow

    # If we want to add a heads-up display in the main viewer window
    show_in_viewer: bool = True

    def __post_init__(self):
        # Validate origin_name presence
        if self.origin_type in ("body", "observer") and not self.origin_name:
            raise ValueError("origin_name must be set when origin_type is 'body' or 'observer'.")
