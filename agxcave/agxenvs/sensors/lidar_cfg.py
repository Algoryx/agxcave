from typing import Literal

from agxcave.agxenvs.utils.configclass import configclass

from .lidar import Lidar
from .sensor_anchor_cfg import SensorAnchorCfg
from .sensor_cfg import SensorCfg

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
    """Configuration for a lidar sensor."""

    class_type: type = Lidar

    name: str = "Lidar_sensor"
    """Name of the lidar sensor instance."""

    model: LidarModelName = "OusterOS1"
    """AGX lidar model to instantiate."""

    anchor: SensorAnchorCfg = SensorAnchorCfg()
    """Specifies how to anchor the lidar to the scene."""

    render_pointcloud: bool = True
    """Whether to render the lidar point cloud."""
