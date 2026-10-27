from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .sensor_cfg import SensorCfg
from .imu import IdealIMU


@configclass
class IdealIMUCfg(SensorCfg):
    """Configuration for an ideal IMU attached to an existing observer frame."""

    class_type: type = IdealIMU
    attachment_frame_name: str = MISSING
    """Full name of the observer frame in the simulation."""

    euler_angle_adjustment: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Additive yaw, pitch, roll adjustment in radians (AGX ZYXr convention)."""
