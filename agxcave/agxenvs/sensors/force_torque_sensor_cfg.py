from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .force_torque_sensor import IdealForceTorqueSensor
from .sensor_cfg import SensorCfg


@configclass
class IdealForceTorqueSensorCfg(SensorCfg):
    """Resolve a native lock joint, its measured body and an observer by their AGX names."""

    class_type: type[IdealForceTorqueSensor] = IdealForceTorqueSensor
    """Sensor class instantiated from this configuration."""

    constraint_name: str = MISSING
    """Full simulation name of the native AGX lock joint whose reaction is measured."""

    body_name: str = MISSING
    """Full simulation name of the connected body on which the lock applies the measured reaction."""

    reference_frame_name: str = MISSING
    """Full simulation name of the observer frame that defines the wrench origin and axes."""

    def validate(self) -> None:
        super().validate()
        for name, value in (
            ("constraint_name", self.constraint_name),
            ("body_name", self.body_name),
            ("reference_frame_name", self.reference_frame_name),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty AGX name.")
