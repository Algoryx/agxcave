# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from typing import Optional, Tuple, Literal

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.ui import Viewer  # your Viewer class

@configclass
class ViewerCfg:
    """
    Configuration for a viewing camera in AGX.
    """
    # must point to the spawner/controller class
    class_type: type = Viewer

    # a name to identify this camera
    name: str = "main_camera"

    # camera pose in world coordinates
    eye:    Tuple[float, float, float] = ( 1.0, -7.0,  2.0)
    center: Tuple[float, float, float] = ( 1.0,  0.0,  1.0)
    up:     Tuple[float, float, float] = ( 0.0,  0.0,  1.0)

    # clipping planes
    near_clip: float               = 0.1
    far_clip:  float               = 100.0

    # optional horizontal field of view in degrees
    fov: Optional[float]           = None

    # only matters if you capture rgb‐array
    resolution: Tuple[int, int]    = (640, 480)

    # render only every k simulation steps (1 = every step)
    render_every: int              = 1


@configclass
class SceneDecoratorCfg:
    """
    Configuration for decorating a scene with a specific AGX rendering style.
    """

    # a name to identify this camera
    name: str = "scene_decorator"

    # render background colour
    # NOTE: Can also be vec3, or two colours, or four, to create gradients.
    background_colour: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)

    enable_logo: bool = False
    enable_shadows: bool = False
    shadow_method: Literal[0, 1, 2] = 0


SCENE_DECORATOR_CFG = SceneDecoratorCfg()
VIEWER_CFG = ViewerCfg()
