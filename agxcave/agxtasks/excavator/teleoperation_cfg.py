# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

import agxSDK

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.ui.teleop_cfg import JoystickControlCfg, KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.teleoperation_utils import (
    create_env_cfg_with_teleoperation as _create_env_cfg_with_teleoperation,
)


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "boom_left_hinge_joint": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F1,
                key_negative=agxSDK.GuiEventListener.KEY_F2,
                doc="'F1'/'F2' for positive/negative",
                increment=0.1,
                max_value=0.5,
                min_value=-0.5,
            ),
            "arm_hinge_joint": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F3,
                key_negative=agxSDK.GuiEventListener.KEY_F4,
                doc="'F3'/'F4' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "bucket_curl_hinge_joint": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F5,
                key_negative=agxSDK.GuiEventListener.KEY_F6,
                doc="'F5'/'F6' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "bucket_rot_hinge_joint": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_Left,
                key_negative=agxSDK.GuiEventListener.KEY_Right,
                doc="'Left arrow'/'Right arrow' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "bucket_left_tilt_prismatic_joint": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F7,
                key_negative=agxSDK.GuiEventListener.KEY_F8,
                doc="'F7'/'F8' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "slew_hinge_joint": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F9,
                key_negative=agxSDK.GuiEventListener.KEY_F10,
                doc="'F9'/'F10' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
        }
    )


@configclass
class JoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        joint_mappings={
            "boom_left_hinge_joint": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=4,
                doc="Boom - right stick up/down (ISO)",
                max_value=1.0,
                min_value=-1.0,
                deadzone=0.1,
            ),
            "arm_hinge_joint": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=1,
                doc="Arm - left stick up/down (ISO)",
                max_value=2.0,
                min_value=-2.0,
                deadzone=0.1,
            ),
            "bucket_curl_hinge_joint": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=3,
                doc="Bucket curl - right stick left/right (ISO)",
                max_value=1.0,
                min_value=-1.0,
                deadzone=0.1,
            ),
            "slew_hinge_joint": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=0,
                doc="Slew - left stick left/right (ISO)",
                max_value=1.0,
                min_value=-1.0,
                deadzone=0.1,
            ),
            "bucket_rot_hinge_joint": JoystickControlCfg.JointAxisMappingCfg(
                button_positive=5,  # R1
                button_negative=4,  # L1
                doc="Bucket rotation - R1/L1",
                max_value=1.0,
                min_value=-1.0,
            ),
            "bucket_left_tilt_prismatic_joint": JoystickControlCfg.JointAxisMappingCfg(
                hat_axis="y",  # D-pad up/down for discrete control
                doc="Bucket tilt - D-pad up/down",
                max_value=0.5,
                min_value=-0.5,
            ),
        }
    )


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str = "joystick",
    show_transitions: bool = False,
):
    """Create rock capturing configuration with teleoperation support.

    Args:
        cfg: Environment configuration
        device_type: "keyboard", "joystick"

    Returns:
        RockCapturingEnvCfg: Configured environment
    """

    return _create_env_cfg_with_teleoperation(
        cfg,
        KeyboardTeleoperationCfg,
        JoystickTeleoperationCfg,
        device_type,
        show_transitions,
    )
