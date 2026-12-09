from agxcave.agxenvs.utils.configclass import configclass

from .camera import Camera
from .sensor_anchor_cfg import SensorAnchorCfg
from .sensor_cfg import SensorCfg


@configclass
class CameraCfg(SensorCfg):
    """Configuration of a camera sensor."""

    class_type: type = Camera

    # Camera parameters
    width: int = 640
    height: int = 480
    fovy: float = 64.0
    near: float = 0.1
    far: float = 1000.0
    depth_camera: bool = False

    anchor: SensorAnchorCfg = SensorAnchorCfg()
    """Camera pose. The camera looks along the anchor's +X axis with +Z up."""

    show_in_viewer: bool = True
    """Show a preview of the camera output in the main viewer window."""
