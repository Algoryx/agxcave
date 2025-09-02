# Configuration for bucket camera sensor that follows rigid body frames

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
    # Frame following parameters
    frame_name: str = "bucket_tip"  # Name of observer frame to follow
    # Camera position relative to the frame
    eye_relative: tuple = (0.0, -0.5, 0.3)  # Camera: behind, side, above
    center_relative: tuple = (0.0, -3.0, -1.0)  # Look: forward/down
    up: tuple = (0.0, 0.0, 1.0)  # Up direction (usually world Z)
