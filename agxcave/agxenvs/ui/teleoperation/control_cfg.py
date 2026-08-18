from agxcave.agxenvs.utils.configclass import configclass
from .control import TeleoperationControl


@configclass
class TeleoperationControlCfg:
    """Base configuration for teleoperation."""

    class_type: type[TeleoperationControl] = TeleoperationControl
