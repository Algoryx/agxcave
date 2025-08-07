# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg


@configclass
class KomatsuExcavatorCfg(ArticulationCfg):
    class_type: type = KomatsuExcavator
    create_visual: bool = True
    signal_interface_name = "excavator.rl_interface"
    name = "komatsu_excavator"
    disable_gravity: bool = False


KOMATSU_EXCAVATOR_CFG = KomatsuExcavatorCfg(
    init_joint_pos={
        "Scene.excavator.RightBoomPrismatic": 0.15,
        "Scene.excavator.ArmPrismatic": 0.4,
        "Scene.excavator.BucketPrismatic": 0,
        "Scene.excavator.RightTiltPrismatic": 0,
        "Scene.excavator.TiltRotHinge": 0,
    }
)
