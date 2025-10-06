# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from typing import Tuple, Literal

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

    # Camera pose
    # Expressed in work coordinates if origin_type is "world"
    # Expressed relative to the body frame if origin_type is "asset_body"
    eye: Tuple[float, float, float] = ( 1.0, -7.0,  2.0)
    center: Tuple[float, float, float] = ( 1.0,  0.0,  1.0)
    up: Tuple[float, float, float] = ( 0.0,  0.0,  1.0)  # Not used for origin_type "asset_body"

    # clipping planes
    near_clip: float = 0.1
    far_clip:  float = 200.0

    # Field of view in degrees.
    # Good to configure when origin_type is "asset_body"
    fov: float | None = None

    # The reference frame for the camera pose.
    origin_type: Literal["world", "asset_body"] = "world"

    asset_name: str | None = None
    body_name: str | None = None


VIEWER_CFG = ViewerCfg()
