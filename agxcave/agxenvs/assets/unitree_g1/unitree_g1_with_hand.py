from pathlib import Path
from typing import Literal

from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.openplx_cfg import OpenplxCfg, Physics3DReadMode
from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg

from .unitree_g1_common import UNITREE_G1_BODY_CONTROLLERS, UNITREE_G1_BODY_JOINT_POSITIONS


UnitreeG1WithHandControlModels = Literal["SceneUnitreeG1WithHandToolPositionControl"]


# These are the 14 additional joints from Unitree's articulated-hand URDF.
# Each hand has three thumb joints plus two middle- and index-finger joints.
#
# The small mirrored thumb retraction and shoulder-roll opening form the
# validated G1-with-hand resting pose. They keep the large thumb meshes clear
# of the same-side hips in the crouched standing configuration. This belongs
# only to the articulated-hand asset: the 29-DoF G1 keeps its established
# body-only neutral pose.
UNITREE_G1_WITH_HAND_OPEN_FINGER_JOINT_POSITIONS: dict[str, float] = {
    f"unitreeG1.{side}_hand_{finger}_{index}_joint": 0.0
    for side in ("left", "right")
    for finger, indices in (("thumb", range(3)), ("middle", range(2)), ("index", range(2)))
    for index in indices
}

# Start from the canonical URDF-open hand, then override only the resting
# thumb joints needed for clearance while the arms are parked by the hips.
UNITREE_G1_WITH_HAND_FINGER_JOINT_POSITIONS: dict[str, float] = {
    **UNITREE_G1_WITH_HAND_OPEN_FINGER_JOINT_POSITIONS,
}
UNITREE_G1_WITH_HAND_FINGER_JOINT_POSITIONS.update(
    {
        "unitreeG1.left_hand_thumb_1_joint": 0.85,
        "unitreeG1.left_hand_thumb_2_joint": 0.96,
        "unitreeG1.right_hand_thumb_1_joint": -0.85,
        "unitreeG1.right_hand_thumb_2_joint": -0.96,
    }
)

UNITREE_G1_WITH_HAND_JOINT_POSITIONS: dict[str, float] = {
    **UNITREE_G1_BODY_JOINT_POSITIONS,
    "unitreeG1.left_shoulder_roll_joint": 0.18,
    "unitreeG1.right_shoulder_roll_joint": -0.18,
    **UNITREE_G1_WITH_HAND_FINGER_JOINT_POSITIONS,
}

UNITREE_G1_WITH_HAND_JOINT_NAMES: tuple[str, ...] = tuple(UNITREE_G1_WITH_HAND_JOINT_POSITIONS)

# The 29 body-joint gains are shared with the established G1 asset. The
# finger gains are provisional controller values, selected from unloaded,
# pelvis-fixed trajectory sweeps of a finger base, distal finger, and thumb
# base joint. They give stable 2 rad/s tracking without choosing the most
# aggressive tested stiffness. They are not real-robot identification values:
# contact and grasp tests are still required before treating them as physical.
UNITREE_G1_WITH_HAND_CONTROLLERS = {
    **{joint_name: controller_cfg.copy() for joint_name, controller_cfg in UNITREE_G1_BODY_CONTROLLERS.items()},
    **{
        joint_name: ImplicitJointControllerCfg(stiffness=150.0, damping=1.25)
        for joint_name in UNITREE_G1_WITH_HAND_FINGER_JOINT_POSITIONS
    },
}


def make_unitree_g1_with_hand_cfg(model_name: UnitreeG1WithHandControlModels) -> ArticulationCfg:
    return ArticulationCfg(
        model_name=model_name,
        reference_body_name="unitreeG1.pelvis",
        init_state=ArticulationCfg.InitialStateCfg(
            # This matches the current G1 crouched standing pose and spawn
            # height. Retune it only after the articulated hand model's body
            # dynamics have been checked against the 29-DoF baseline.
            pos=(0.0, 0.0, 0.772),
            joint_pos=UNITREE_G1_WITH_HAND_JOINT_POSITIONS,
        ),
        plx_cfg=OpenplxCfg(
            bundle_name="UnitreeG1WithHand",
            model_path=Path(__file__).parent / "openPLX_with_hand/unitree_g1_with_hand.openplx",
            signal_interface_name="rl_interface",
            read_mode=Physics3DReadMode(),
        ),
        joint_names=UNITREE_G1_WITH_HAND_JOINT_NAMES,
        controllers=UNITREE_G1_WITH_HAND_CONTROLLERS,
    )


UNITREE_G1_WITH_HAND_CFG = make_unitree_g1_with_hand_cfg("SceneUnitreeG1WithHandToolPositionControl")
