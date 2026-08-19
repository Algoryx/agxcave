from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .contact_sensor import ContactSensor
from .sensor_cfg import SensorCfg


@configclass
class ContactSensorCfg(SensorCfg):
    """Configuration for net contact-force queries on articulation bodies.

    ``body_names`` are relative to ``model_name`` and resolve as
    ``<model_name>.<body_name>`` when the sensor is constructed. The resulting
    sensor returns one signed world-frame net contact-force vector per body in
    ``body_names`` order.
    """

    class_type: type = ContactSensor
    model_name: str = MISSING
    body_names: tuple[str, ...] = MISSING
