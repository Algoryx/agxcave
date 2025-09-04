# Viktor Wiberg | viktor.wiberg@algoryx.com

from pathlib import Path
from typing import ClassVar

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.assets.asset_cfg import ArticulationCfg


@configclass
class KomatsuExcavatorCfg(ArticulationCfg):
    class_type: type = KomatsuExcavator

    # Related to the OpenPLX model.
    plx_bundle_name: ClassVar[str] = "excavator"
    plx_model_name: ClassVar[str] = "KomatsuExcavator"
    plx_signal_interface_name: ClassVar[str] = "signal_interface"
    plx_model_path: ClassVar[Path] = Path(__file__).parent / "openPLX/excavatorPC138US.openplx"

    create_visual: bool = True
    disable_gravity: bool = False


KOMATSU_EXCAVATOR_CFG = KomatsuExcavatorCfg(
    init_joint_pos={
        f"{KomatsuExcavatorCfg.plx_model_name}.RightBoomPrismatic": 0.15,
        f"{KomatsuExcavatorCfg.plx_model_name}.ArmPrismatic": 0.4,
        f"{KomatsuExcavatorCfg.plx_model_name}.BucketPrismatic": 0.0,
        f"{KomatsuExcavatorCfg.plx_model_name}.RightTiltPrismatic": 0.0,
        f"{KomatsuExcavatorCfg.plx_model_name}.TiltRotHinge": 0.0,
    }
)


if __name__ == "__main__":
    print(KomatsuExcavatorCfg.plx_model_name)
