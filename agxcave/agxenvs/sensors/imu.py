from typing import TYPE_CHECKING, cast
from agxcave.agxenvs.sensors.sensor import Sensor

if TYPE_CHECKING:
    from .imu_cfg import IdealIMUCfg


class IdealIMU(Sensor):
    """
    An inertial measurement unit (IMU) that measures velocity, pitch, position, acceleration, etc
    """

    def __init__(
        self,
        cfg: IdealIMUCfg,
    ):
        super().__init__(cfg=cfg)

    def _initialize_impl(self):
        """
        Sub-classes must build their AGX sensor here and store any
        handles they need (e.g. `self._sensor = VirtualCameraSensor(...)`).
        """
        raise NotImplementedError

    # optional per-step hook – scene.update(dt) may call this
    def update(self, dt: float = 0.0):
        pass

    @property
    def data(self):
        raise NotImplementedError

    def reset(self) -> None:
        """Reset episode-specific sensor state."""
        pass

    def close(self) -> None:
        """Release resources that are not automatically garbage collected, e.g. AGX StepEventListeners."""
        pass
