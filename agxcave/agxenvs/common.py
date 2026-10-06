from typing import Literal

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.ui import Viewer


@configclass
class ViewerCfg:
    """Configuration for a viewing camera in AGX."""

    class_type: type = Viewer
    """Class used to construct the viewer."""

    name: str = "main_camera"
    """Name of the viewer."""

    camera_mode: Literal["auto", "free", "orbit"] = "auto"
    """Camera behavior: automatic by origin type, explicitly free, or explicitly orbiting."""

    eye: tuple[float, float, float] = (1.0, -7.0, 2.0)
    """Camera eye point in world coordinates or relative to the configured origin."""

    center: tuple[float, float, float] = (1.0, 0.0, 1.0)
    """Camera look-at point in world coordinates or relative to the configured origin."""

    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    """Camera up direction."""

    near_clip: float = 0.1
    """Near clipping-plane distance."""

    far_clip: float = 2000.0
    """Far clipping-plane distance."""

    fov: float | None = None
    """Optional field of view in degrees."""

    origin_type: Literal["world", "body", "observer"] = "world"
    """Frame in which the camera pose is defined."""

    origin_name: str | None = None
    """Required body or observer name; ignored for a world origin."""

    def __post_init__(self):
        if self.origin_type in ("body", "observer") and not self.origin_name:
            raise ValueError("origin_name must be set when origin_type is 'body' or 'observer'.")
        if self.camera_mode == "orbit" and self.origin_type != "body":
            raise ValueError("origin_type must be 'body' when camera_mode is 'orbit'.")


VIEWER_CFG = ViewerCfg()
