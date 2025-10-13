# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import Literal, Any

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.sensors import SensorCfg
from .lidar import Lidar


LidarModelName = Literal[
    "Generic360HorizontalSweep",
    "Generic360HorizontalSweep10Hz",
    "HorizontalSweep",
    "MechanicalRotation",
    "OusterOS",
    "OusterOS0",
    "OusterOS1",
    "OusterOS2",
]


@configclass
class LidarCfg(SensorCfg):
    class_type: type = Lidar

    # sensor instance name used for the lidar observer frame
    name: str = "Lidar_sensor"

    # Chose lidar model
    model: LidarModelName = "OusterOS1"
    # optional model params. NOTE Currently not used
    model_params: dict[str, Any] = {}

    # where the lidar pose is defined
    origin_type: Literal["body", "observer", "world"] = "observer"
    # Required for "body" and "observer"; Ignored for "world"
    origin_name: str | None = None
    # translational offset from the origin frame
    origin_offset: tuple[float, float, float] = (0, 0, 0)
    # Rotation as angle-axis (angle in rad, (ax, ay, az))
    origin_rotation: tuple[float, tuple[float, float, float]] = (0, (1, 0, 0))

    # If to render the pointcloud
    render_pointcloud: bool = True

    # If true, we create a visual for the lidar frame
    debug_vis: bool = False

    def __post_init__(self):
        # Validate origin_name presence
        if self.origin_type in ("body", "observer") and not self.origin_name:
            raise ValueError("origin_name must be set when origin_type is 'body' or 'observer'.")
