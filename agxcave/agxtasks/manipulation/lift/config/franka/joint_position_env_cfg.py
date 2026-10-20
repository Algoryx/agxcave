from typing import cast

from agxcave.agxenvs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg, JointPositionActionCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import AssetMaterialRef, ContactMaterialCfg, FrictionModelCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.manipulation.lift.lift_env_cfg import GRIPPER_CM_PARAMS, LiftEnvCfg


FRANKA_ARM_JOINTS = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

FRANKA_ARM_DEFAULTS = {
    joint_name: cast(dict[str, float], FRANKA_PANDA_CFG.init_state.joint_pos)[joint_name]
    for joint_name in FRANKA_ARM_JOINTS
}


@configclass
class FrankaCubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        self.scene.robot = FRANKA_PANDA_CFG
        self.scene.left_finger_cube_cm = ContactMaterialCfg(
            entity1=AssetMaterialRef(asset_name="robot", material_name="PandaFingerMaterial"),
            entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
            mode="create",
            parameters=GRIPPER_CM_PARAMS,
            friction_model=FrictionModelCfg(),
        )
        self.scene.right_finger_cube_cm = ContactMaterialCfg(
            entity1=AssetMaterialRef(asset_name="robot", material_name="PandaFingerMaterial"),
            entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
            mode="create",
            parameters=GRIPPER_CM_PARAMS,
            friction_model=FrictionModelCfg(),
        )
        self.actions.arm_action = JointPositionActionCfg(
            asset_name="robot",
            joint_names=FRANKA_ARM_JOINTS,
            scale=0.5,
            offset=FRANKA_ARM_DEFAULTS,
            action_bounds=(-100, 100),
        )
        self.actions.gripper_action = BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=("panda_finger_joint1",),
            open_command={"panda_finger_joint1": 0.04},
            close_command={"panda_finger_joint1": 0.0},
        )
        assert FRANKA_PANDA_CFG.ee_frame_name is not None
        self.commands.object_goal.frame_name = FRANKA_PANDA_CFG.plx_cfg.get_full_name(FRANKA_PANDA_CFG.ee_frame_name)
