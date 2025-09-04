# Viktor Wiberg | viktor.wiberg@algoryx.com

from pathlib import Path
from typing import ClassVar


from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg


@configclass
class KomatsuForwarderCfg(ArticulationCfg):
    class_type: type = Forwarder895

    # Related to the OpenPLX model.
    plx_bundle_name: ClassVar[str] = "forwarder"
    plx_model_name: ClassVar[str] = "Forwarder895"
    plx_signal_interface_name: ClassVar[str] = "signal_interface"
    plx_model_path: ClassVar[Path] = Path(__file__).parent / "openPLX/forwarder895.openplx"


    create_visual: bool = True
    disable_gravity: bool = False


KOMATSU_FORWARDER_CFG = KomatsuForwarderCfg()
