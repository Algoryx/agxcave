import agxSDK

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.ui.teleoperation import joystick_buttons, JoystickControlCfg, KeyboardControlCfg
from agxcave.agxenvs.utils.teleoperation_utils import (
    create_env_cfg_with_teleoperation as _create_env_cfg_with_teleoperation,
)


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "speed": KeyboardControlCfg.ScalarMappingCfg(
                key_increase=agxSDK.GuiEventListener.KEY_Up,
                key_decrease=agxSDK.GuiEventListener.KEY_Down,
                doc="'Up'/'Down' for positive/negative",
                increment=0.5,
                max_value=2.0,
                min_value=-2.0,
            ),
            "steering": KeyboardControlCfg.ScalarMappingCfg(
                key_increase=agxSDK.GuiEventListener.KEY_Left,
                key_decrease=agxSDK.GuiEventListener.KEY_Right,
                doc="'Left'/'Right' for positive/negative",
                increment=0.1,
                max_value=0.5,
                min_value=-0.5,
            ),
            "slew_hinge_joint": KeyboardControlCfg.ScalarMappingCfg(
                key_increase="1",
                key_decrease="2",
                doc="'1'/'2' for positive/negative",
                increment=0.3,
                max_value=0.6,
                min_value=-0.6,
            ),
            "boom_prismatic_joint": KeyboardControlCfg.ScalarMappingCfg(
                key_increase="3",
                key_decrease="4",
                doc="'3'/'4' for positive/negative",
                increment=0.2,
                max_value=0.4,
                min_value=-0.4,
            ),
            "stick_prismatic_joint": KeyboardControlCfg.ScalarMappingCfg(
                key_increase="5",
                key_decrease="6",
                doc="'5'/'6' for positive/negative",
                increment=0.25,
                max_value=0.5,
                min_value=-0.5,
            ),
            "extension_prismatic_joint": KeyboardControlCfg.ScalarMappingCfg(
                key_increase="7",
                key_decrease="8",
                doc="'7'/'8' for positive/negative",
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
            "grapple_grip_hinge_joint": KeyboardControlCfg.ScalarMappingCfg(
                key_increase=agxSDK.GuiEventListener.KEY_F1,
                key_decrease=agxSDK.GuiEventListener.KEY_F2,
                doc="'F1'/'F2' for positive/negative",
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
            "grapple_rotate_hinge_joint": KeyboardControlCfg.ScalarMappingCfg(
                key_increase=agxSDK.GuiEventListener.KEY_F3,
                key_decrease=agxSDK.GuiEventListener.KEY_F4,
                doc="'F3'/'F4' for positive/negative",
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
        }
    )


@configclass
class JoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        action_mappings={
            # base
            "speed": JoystickControlCfg.ScalarButtonMappingCfg(
                button_increase=joystick_buttons.Button.R2,
                button_decrease=joystick_buttons.Button.L2,
                doc="Vehicle speed - left stick up/down",
                magnitude=2.0,
            ),
            "steering": JoystickControlCfg.ScalarAnalogMappingCfg(
                axis_id=0,
                doc="Vehicle steering - left stick left/right",
                magnitude=0.5,
                thumbstick_deadzone=0.1,
                is_inverted=True,
            ),
            # crane
            "slew_hinge_joint": JoystickControlCfg.ScalarHatMappingCfg(
                hat_axis="x",
                doc="Slew - D-pad left/right",
                magnitude=0.5,
            ),
            "boom_prismatic_joint": JoystickControlCfg.ScalarAnalogMappingCfg(
                axis_id=4,
                doc="Boom - right stick up/down",
                magnitude=0.5,
                thumbstick_deadzone=0.1,
                is_inverted=True,
            ),
            "stick_prismatic_joint": JoystickControlCfg.ScalarAnalogMappingCfg(
                axis_id=3,
                doc="Stick - right stick left/right",
                magnitude=1.0,
                thumbstick_deadzone=0.1,
                is_inverted=True,
            ),
            "extension_prismatic_joint": JoystickControlCfg.ScalarButtonMappingCfg(
                button_increase=joystick_buttons.Button.L1,
                button_decrease=joystick_buttons.Button.R1,
                doc="Extension - R1/L1",
                magnitude=1.0,
            ),
            "grapple_grip_hinge_joint": JoystickControlCfg.ScalarButtonMappingCfg(
                button_increase=joystick_buttons.Button.CROSS,
                button_decrease=joystick_buttons.Button.CIRCLE,
                doc="Grapple grip - X/O",
                magnitude=1.0,
            ),
            "grapple_rotate_hinge_joint": JoystickControlCfg.ScalarHatMappingCfg(
                hat_axis="y",
                doc="Grapple rotation",
                magnitude=1.0,
            ),
        }
    )


def create_env_cfg_with_teleoperation(
    cfg,
    device_type: str = "joystick",
    show_transitions: bool = False,
):
    """Create rock capturing configuration with teleoperation support.

    Args:
        cfg: Environment configuration
        device_type: "keyboard", "joystick"

    Returns:
        Configured environment
    """

    return _create_env_cfg_with_teleoperation(
        cfg,
        KeyboardTeleoperationCfg,
        JoystickTeleoperationCfg,
        device_type,
        show_transitions,
    )
