from dataclasses import dataclass
from typing import Tuple, Optional

@dataclass
class CameraCfg:
    """
    Configuration for a viewing camera in AGX.
    """
    # a name to identify it
    name: str = "main_camera"

    # camera pose in world coordinates
    eye:    Tuple[float, float, float] = (1.0, -7.0, 2.0)
    center: Tuple[float, float, float] = (1.0,  0.0, 1.0)
    up:     Tuple[float, float, float] = (0.0,  0.0, 1.0)

    # clipping planes
    near_clip: float = 0.1
    far_clip:  float = 100.0

    # optional FOV in degrees (horizontal)
    fov: Optional[float] = None

    # resolution only matters if you capture rgb_array
    resolution: Tuple[int, int] = (640, 480)

    # render only every k simulation steps (1 = every step)
    render_every: int = 1

CAMERA_CFG = CameraCfg()