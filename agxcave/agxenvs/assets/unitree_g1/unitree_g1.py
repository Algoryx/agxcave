from pathlib import Path
from typing import Literal

from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg, Physics3DReadMode

from .unitree_g1_common import UNITREE_G1_BODY_CONTROLLERS, UNITREE_G1_BODY_JOINT_POSITIONS


UnitreeG1ControlModels = Literal[
    "SceneUnitreeG1ToolTorqueControl",
    "SceneUnitreeG1ToolPositionControl",
]


UNITREE_G1_JOINT_POSITIONS = dict(UNITREE_G1_BODY_JOINT_POSITIONS)

UNITREE_G1_JOINT_NAMES: tuple[str, ...] = tuple(UNITREE_G1_JOINT_POSITIONS)

UNITREE_G1_CONTROLLERS = {
    joint_name: controller_cfg.copy() for joint_name, controller_cfg in UNITREE_G1_BODY_CONTROLLERS.items()
}


def make_unitree_g1_cfg(model_name: UnitreeG1ControlModels) -> ArticulationCfg:
    return ArticulationCfg(
        model_name=model_name,
        reference_body_name="unitreeG1.pelvis",
        init_state=ArticulationCfg.InitialStateCfg(
            # With the crouched joint pose above, z=0.772 m starts the feet at
            # ground contact. The relaxed standing pelvis height is ~0.769 m.
            # Retune this height if the initial joint pose is changed.
            pos=(0.0, 0.0, 0.772),
            joint_pos=UNITREE_G1_JOINT_POSITIONS,
        ),
        plx_cfg=OpenplxCfg(
            bundle_name="",
            model_path=Path(__file__).parent / "openPLX/unitree_g1.openplx",
            signal_interface_name="rl_interface",
            read_mode=Physics3DReadMode(),
        ),
        joint_names=UNITREE_G1_JOINT_NAMES,
        controllers=UNITREE_G1_CONTROLLERS,
    )


UNITREE_G1_CFG = make_unitree_g1_cfg("SceneUnitreeG1ToolPositionControl")
