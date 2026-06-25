import agxSDK

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.GoFa.gofa_cfg import GOFA_WIDE_GRIPPER_CFG
from agxcave.agxenvs.ui.teleop_cfg import CartesianJoystickControlCfg, JoystickControlCfg, KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.teleoperation_utils import (
    create_env_cfg_with_teleoperation as _create_env_cfg_with_teleoperation,
)


GOFA_ARM_JOINT_NAMES = GOFA_WIDE_GRIPPER_CFG.joint_names[:-1]
GOFA_GRIPPER_JOINT_NAME = GOFA_WIDE_GRIPPER_CFG.joint_names[-1]
NO_LIMIT = float("inf")


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "joint1": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="1",
                key_negative="2",
                doc="'1'/'2' for joint1",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "joint2": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="3",
                key_negative="4",
                doc="'3'/'4' for joint2",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "joint3": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="5",
                key_negative="6",
                doc="'5'/'6' for joint3",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "joint4": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="7",
                key_negative="8",
                doc="'7'/'8' for joint4",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "joint5": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F1,
                key_negative=agxSDK.GuiEventListener.KEY_F2,
                doc="'F1'/'F2' for joint5",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            "joint6": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F3,
                key_negative=agxSDK.GuiEventListener.KEY_F4,
                doc="'F3'/'F4' for joint6",
                increment=0.5,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
            GOFA_GRIPPER_JOINT_NAME: KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="o",
                key_negative="p",
                doc="'o'/'p' to open/close gripper",
                increment=1.0,
                max_value=NO_LIMIT,
                min_value=-NO_LIMIT,
            ),
        }
    )


def _dummy_joint_mappings() -> dict[str, JoystickControlCfg.JointAxisMappingCfg]:
    return {
        joint_name: JoystickControlCfg.JointAxisMappingCfg(doc=joint_name) for joint_name in GOFA_ARM_JOINT_NAMES
    } | {GOFA_GRIPPER_JOINT_NAME: JoystickControlCfg.JointAxisMappingCfg(doc="gripper")}


@configclass
class JoystickTeleoperationCfg:
    joystick_control = CartesianJoystickControlCfg(
        joint_mappings=_dummy_joint_mappings(),
        position_step=0.002,
        rotation_step=1.5,
        workspace_min=(-NO_LIMIT, -NO_LIMIT, -NO_LIMIT),
        workspace_max=(NO_LIMIT, NO_LIMIT, NO_LIMIT),
    )


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str = "joystick",
    show_transitions: bool = False,
):
    return _create_env_cfg_with_teleoperation(
        cfg,
        KeyboardTeleoperationCfg,
        JoystickTeleoperationCfg,
        device_type,
        show_transitions,
    )
