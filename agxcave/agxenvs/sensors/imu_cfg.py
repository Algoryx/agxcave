from agxcave.agxenvs.sensors import SensorCfg
from agxcave.agxenvs.utils.configclass import configclass

from .imu import IdealIMU


@configclass
class IdealIMUCfg(SensorCfg):
    class_type: type = IdealIMU
