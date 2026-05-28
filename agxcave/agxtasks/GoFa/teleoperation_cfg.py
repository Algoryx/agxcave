import agxSDK

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.ui.teleop_cfg import CartesianJoystickControlCfg, JoystickControlCfg, KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.teleoperation_utils import (
    create_env_cfg_with_teleoperation as _create_env_cfg_with_teleoperation,
)
from agxcave.agxenvs.assets.GoFa import ARM_JOINT_NAMES, GRIPPER_JOINT_NAME

GOFA_ARM_KEYBOARD_LIMITS = {
    "joint1": (-3.141592653589793, 3.141592653589793),
    "joint2": (-3.141592653589793, 3.141592653589793),
    "joint3": (-3.9269908169872414, 1.4835298641951802),
    "joint4": (-3.141592653589793, 3.141592653589793),
    "joint5": (-3.141592653589793, 3.141592653589793),
    "joint6": (-3.141592653589793, 3.141592653589793),
}


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "joint1": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="1",
                key_negative="2",
                doc="'1'/'2' for joint1",
                increment=0.1,
                max_value=GOFA_ARM_KEYBOARD_LIMITS["joint1"][1],
                min_value=GOFA_ARM_KEYBOARD_LIMITS["joint1"][0],
            ),
            "joint2": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="3",
                key_negative="4",
                doc="'3'/'4' for joint2",
                increment=0.1,
                max_value=GOFA_ARM_KEYBOARD_LIMITS["joint2"][1],
                min_value=GOFA_ARM_KEYBOARD_LIMITS["joint2"][0],
            ),
            "joint3": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="5",
                key_negative="6",
                doc="'5'/'6' for joint3",
                increment=0.1,
                max_value=GOFA_ARM_KEYBOARD_LIMITS["joint3"][1],
                min_value=GOFA_ARM_KEYBOARD_LIMITS["joint3"][0],
            ),
            "joint4": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="7",
                key_negative="8",
                doc="'7'/'8' for joint4",
                increment=0.1,
                max_value=GOFA_ARM_KEYBOARD_LIMITS["joint4"][1],
                min_value=GOFA_ARM_KEYBOARD_LIMITS["joint4"][0],
            ),
            "joint5": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F1,
                key_negative=agxSDK.GuiEventListener.KEY_F2,
                doc="'F1'/'F2' for joint5",
                increment=0.1,
                max_value=GOFA_ARM_KEYBOARD_LIMITS["joint5"][1],
                min_value=GOFA_ARM_KEYBOARD_LIMITS["joint5"][0],
            ),
            "joint6": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F3,
                key_negative=agxSDK.GuiEventListener.KEY_F4,
                doc="'F3'/'F4' for joint6",
                increment=0.1,
                max_value=GOFA_ARM_KEYBOARD_LIMITS["joint6"][1],
                min_value=GOFA_ARM_KEYBOARD_LIMITS["joint6"][0],
            ),
            GRIPPER_JOINT_NAME: KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="o",
                key_negative="p",
                doc="'o'/'p' to open/close gripper",
                increment=1.0,
                max_value=1.0,
                min_value=-1.0,
            ),
        }
    )


def _dummy_joint_mappings() -> dict[str, JoystickControlCfg.JointAxisMappingCfg]:
    return {joint_name: JoystickControlCfg.JointAxisMappingCfg(doc=joint_name) for joint_name in ARM_JOINT_NAMES} | {
        GRIPPER_JOINT_NAME: JoystickControlCfg.JointAxisMappingCfg(doc="gripper")
    }


@configclass
class JoystickTeleoperationCfg:
    joystick_control = CartesianJoystickControlCfg(
        joint_mappings=_dummy_joint_mappings(),
        position_step=0.002,
        rotation_step=1.5,
        workspace_min=(-0.3, -0.4, 0.05),
        workspace_max=(1.0, 0.4, 0.8),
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
