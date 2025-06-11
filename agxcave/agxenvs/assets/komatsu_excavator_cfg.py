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
    # specify signals corresponding to action space
    input_signals = ['in_vel_l_boom_cyl',
                     'in_vel_r_boom_cyl',
                     'in_vel_arm_cyl',
                     'in_vel_bucket_cyl',
                     'in_vel_bucket_rot',
                     'in_vel_l_tilt_cyl',
                     'in_vel_r_tilt_cyl'
                     ]

    # add the name of the robot
    name = "komatsu_excavator"

    # optional global flags
    disable_gravity: bool  = False

KOMATSU_EXCAVATOR_CFG =  KomatsuExcavatorCfg()
