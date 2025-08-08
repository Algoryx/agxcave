# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg


@configclass
class KomatsuForwarderCfg(ArticulationCfg):
    class_type: type = Forwarder895
    create_visual: bool = True
    signal_interface_name = "forwarder.signal_interface"
    name = "komatsu_excavator"
    disable_gravity: bool = False


KOMATSU_FORWARDER_CFG = KomatsuForwarderCfg()
