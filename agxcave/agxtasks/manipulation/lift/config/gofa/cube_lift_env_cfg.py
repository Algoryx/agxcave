from typing import override

from agxcave.agxenvs.assets.GoFa.gofa import GOFA_DEFAULT_JOINT_POSITIONS, GOFA_5_SCHUNK_EGPC_THIN_FINGER_PAD_CFG
from agxcave.agxenvs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    JointPositionActionCfg,
    TaskSpacePoseActionCfg,
    TaskSpacePositionActionCfg,
)
from agxcave.agxenvs.scene.materials.contact_material_cfg import AssetMaterialRef, ContactMaterialCfg, FrictionModelCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.manipulation.lift.lift_env_cfg import GRIPPER_CM_PARAMS, LiftEnvCfg

GOFA_ARM_JOINTS = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)

GOFA_ARM_DEFAULTS = {joint_name: GOFA_DEFAULT_JOINT_POSITIONS[joint_name] for joint_name in GOFA_ARM_JOINTS}


@configclass
class GoFaCubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        self.scene.robot = GOFA_5_SCHUNK_EGPC_THIN_FINGER_PAD_CFG
        self.scene.left_finger_cube_cm = ContactMaterialCfg(
            entity1=AssetMaterialRef(asset_name="robot", material_name="SchunkEGPC.FingerMaterial"),
            entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
            mode="create",
            parameters=GRIPPER_CM_PARAMS,
            friction_model=FrictionModelCfg(),
        )
        self.scene.right_finger_cube_cm = ContactMaterialCfg(
            entity1=AssetMaterialRef(asset_name="robot", material_name="SchunkEGPC.FingerMaterial"),
            entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
            mode="create",
            parameters=GRIPPER_CM_PARAMS,
            friction_model=FrictionModelCfg(),
        )
        self.commands.object_goal.frame_name = (
            f"{GOFA_5_SCHUNK_EGPC_THIN_FINGER_PAD_CFG.plx_cfg.model_name}."
            f"{GOFA_5_SCHUNK_EGPC_THIN_FINGER_PAD_CFG.ee_frame_name}"
        )


@configclass
class GoFaJointSpaceCubeLiftEnvCfg(GoFaCubeLiftEnvCfg):
    @override
    def __post_init__(self):
        super().__post_init__()

        self.scene.cube.size = (0.018, 0.018, 0.018)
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


@configclass
class GoFaTaskSpacePositionCubeLiftEnvCfg(GoFaCubeLiftEnvCfg):
    @override
    def __post_init__(self):
        super().__post_init__()

        self.actions.arm_action = TaskSpacePositionActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=0.5,
            action_bounds=(-0.1, 0.1),
            use_relative_targets=True,
        )
        self.actions.gripper_action = BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=("tool.joint_left_finger",),
            open_command={"tool.joint_left_finger": 0.02},
            close_command={"tool.joint_left_finger": 0.0},
        )


@configclass
class GoFaTaskSpacePoseCubeLiftEnvCfg(GoFaCubeLiftEnvCfg):
    @override
    def __post_init__(self):
        super().__post_init__()

        self.actions.arm_action = TaskSpacePoseActionCfg(
            asset_name="robot",
            chain_name="arm",
            scale=0.5,
            action_bounds=(-0.1, 0.1),
            use_relative_targets=True,
        )
        self.actions.gripper_action = BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=("tool.joint_left_finger",),
            open_command={"tool.joint_left_finger": 0.02},
            close_command={"tool.joint_left_finger": 0.0},
        )
