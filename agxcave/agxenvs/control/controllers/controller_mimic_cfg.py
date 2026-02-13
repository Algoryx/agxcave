from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass

from .controller_base_cfg import JointControllerBaseCfg
from . import controller_mimic


@configclass
class MimicJointControllerCfg(JointControllerBaseCfg):
    """Config for a mimic controller"""

    class_type: type = controller_mimic.MimicJointController

    mimic: str = MISSING
