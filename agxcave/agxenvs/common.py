from typing import Literal

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.ui import Viewer

@configclass
class ViewerCfg:
    """
    Configuration for a viewing camera in AGX.
    """
    class_type: type = Viewer

    name: str = "main_camera"

    # Camera pose
    # Expressed in work coordinates if origin_type is "world"
    # Expressed relative to the body frame if origin_type is "body"
    # Expressed relative to the observer frame if origin_type is "observer"
    eye: tuple[float, float, float] = ( 1.0, -7.0,  2.0)
    center: tuple[float, float, float] = ( 1.0,  0.0,  1.0)
    up: tuple[float, float, float] = ( 0.0,  0.0,  1.0)  # Not used for origin_type "body"

    # clipping planes
    near_clip: float = 0.1
    far_clip:  float = 200.0

    # Field of view in degrees.
    # Good to configure when origin_type is "body" or "observer"
    fov: float | None = None

    # Frame in which eye/center are defined.
    origin_type: Literal["world", "body", "observer"] = "world"

    # Required for "body" and "observer"; Ignored for "world"
    origin_name: str | None = None

    def __post_init__(self):
        if self.origin_type in ("body", "observer") and not self.origin_name:
            raise ValueError("origin_name must be set when origin_type is 'body' or 'observer'.")


VIEWER_CFG = ViewerCfg()
