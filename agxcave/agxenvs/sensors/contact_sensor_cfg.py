from agxcave.agxenvs.utils.configclass import MISSING, configclass

from .contact_sensor import ContactSensor
from .sensor_cfg import SensorCfg


@configclass
class ContactSensorCfg(SensorCfg):
    """Configuration for net contact-force queries on articulation bodies."""

    class_type: type = ContactSensor
    model_name: str = MISSING
    body_names: tuple[str, ...] = MISSING
