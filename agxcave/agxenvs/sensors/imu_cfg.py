from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .sensor_cfg import SensorCfg
from .imu import IdealIMU


@configclass
class IdealIMUCfg(SensorCfg):
    """Configuration for an ideal Inertial Measurement Unit."""

    class_type: type = IdealIMU
    attachment_frame_name: str = MISSING
    """Full simulation name of the observer frame used by the IMU."""

    euler_angle_adjustment: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Additive yaw, pitch, roll adjustment in radians (AGX ZYXr convention)."""
