from agxcave.agxenvs.assets.GoFa.gofa import GOFA_WIDE_GRIPPER_CFG
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    JointPositionActionCfg,
    TaskSpacePoseActionCfg,
)
from agxcave.agxenvs.scene.materials.contact_material_cfg import AssetMaterialRef, ContactMaterialCfg, FrictionModelCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.manipulation.lift.lift_env_cfg import GRIPPER_CM_PARAMS, LiftEnvCfg
from agxcave.agxtasks.manipulation.lift.lift_vision_env_cfg import LiftVisionEnvCfg

GOFA_ARM_JOINTS = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)

GOFA_ARM_DEFAULTS = {
    joint_name: GOFA_WIDE_GRIPPER_CFG.init_state.joint_pos[joint_name]
    for joint_name in GOFA_ARM_JOINTS  # type: ignore
}


def _configure_gofa_base_env(self):
    self.scene.robot = GOFA_WIDE_GRIPPER_CFG
    self.scene.left_finger_cube_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name="GoFaFingerMaterial"),
        entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        mode="create",
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )
    self.scene.right_finger_cube_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name="GoFaFingerMaterial"),
        entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        mode="create",
        parameters=GRIPPER_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )
    self.actions.arm_action = JointPositionActionCfg(
        asset_name="robot",
        joint_names=GOFA_ARM_JOINTS,
        scale=0.5,
        offset=GOFA_ARM_DEFAULTS,
        action_bounds=(-100, 100),
    )
    self.actions.gripper_action = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=("tool.joint_left_finger",),
        open_command={"tool.joint_left_finger": 0.02},
        close_command={"tool.joint_left_finger": 0.0},
    )
    self.commands.object_goal.frame_name = f"{GOFA_WIDE_GRIPPER_CFG.model_name}.{GOFA_WIDE_GRIPPER_CFG.ee_frame_name}"


@configclass
class GoFaCubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        _configure_gofa_base_env(self)


@configclass
class GoFaCubeLiftVisionEnvCfg(LiftVisionEnvCfg):
    def __post_init__(self):
        _configure_gofa_base_env(self)

        self.scene.over_the_shoulder_view.origin_name = (
            f"{GOFA_WIDE_GRIPPER_CFG.model_name}.{GOFA_WIDE_GRIPPER_CFG.reference_body_name}"
        )
        self.scene.first_person_view.origin_name = (
            f"{GOFA_WIDE_GRIPPER_CFG.model_name}.{GOFA_WIDE_GRIPPER_CFG.ee_frame_name}"
        )
        self.scene.side_view.origin_name = (
            f"{GOFA_WIDE_GRIPPER_CFG.model_name}.{GOFA_WIDE_GRIPPER_CFG.reference_body_name}"
        )


@configclass
class GoFaCubeLiftTaskSpacePoseVisionEnvCfg(GoFaCubeLiftVisionEnvCfg):
    """GoFa vision lift task controlled with relative end-effector pose commands."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action = TaskSpacePoseActionCfg(
            asset_name="robot",
            use_relative_targets=True,
            chain_name="arm",
        )
