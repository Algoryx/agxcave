# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg

@configclass
class KomatsuExcavatorCfg(ArticulationCfg):
    # point to the class that builds this articulation
    class_type: type = KomatsuExcavator

    # auto-create visuals for each body?
    create_visual: bool = True

    # the name of the signal interface
    signal_interface_name = "rl_interface"

    # add the name of the robot
    name = "komatsu_excavator"

    # optional global flags
    disable_gravity: bool  = False

KOMATSU_EXCAVATOR_CFG =  KomatsuExcavatorCfg()
