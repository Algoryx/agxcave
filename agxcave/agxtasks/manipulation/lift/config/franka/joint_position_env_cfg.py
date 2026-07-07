from agxcave.agxenvs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg, JointPositionActionCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import AssetMaterialRef, ContactMaterialCfg, FrictionModelCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.manipulation.lift.lift_env_cfg import GRIPPER_CM_PARAMS, LiftEnvCfg
from agxcave.agxtasks.manipulation.lift.lift_vision_env_cfg import LiftVisionEnvCfg
from agxcave.agxenvs.sensors import CameraSensorCfg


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
    joint_name: FRANKA_PANDA_CFG.init_state.joint_pos[joint_name] for joint_name in FRANKA_ARM_JOINTS
}


def _configure_franka_base_env(self):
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
    self.commands.object_goal.frame_name = f"{FRANKA_PANDA_CFG.model_name}.{FRANKA_PANDA_CFG.ee_frame_name}"


@configclass
class FrankaCubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        _configure_franka_base_env(self)


@configclass
class FrankaCubeLiftVisionEnvCfg(LiftVisionEnvCfg):
    def __post_init__(self):
        _configure_franka_base_env(self)

        self.scene.third_person_view = CameraSensorCfg(
            origin_type="body",
            origin_name=f"{FRANKA_PANDA_CFG.model_name}.{FRANKA_PANDA_CFG.reference_body_name}",
            show_in_viewer=True,
            width=640,
            height=480,
            fovy=60.0,
            near=0.1,
            far=100.0,
            depth_camera=False,
            eye_relative=(0.0629, -0.1673, 1.2),
            center_relative=(0.4013, -0.0227, 0.5440),
            up=(0.9071, 0.2053, 0.3674),
        )

        self.scene.first_person_view = CameraSensorCfg(
            origin_type="observer",
            origin_name=f"{FRANKA_PANDA_CFG.model_name}.{FRANKA_PANDA_CFG.ee_frame_name}",
            show_in_viewer=False,
            width=640,
            height=480,
            fovy=60.0,
            near=0.1,
            far=100.0,
            depth_camera=False,
            eye_relative=(0.0, 0.0, -0.11),
            center_relative=(0.0, 0, 0.0),
            up=(0.0, 0.1, 0.0),
        )
