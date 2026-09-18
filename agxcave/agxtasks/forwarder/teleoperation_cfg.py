from agxcave.agxenvs.manager_based_env_cfg import ManagerBasedEnvCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.ui.teleoperation import AnalogAxis, Button, JoystickControlCfg, Key, KeyboardControlCfg
from agxcave.agxenvs.utils.teleoperation_utils import add_teleoperation_to_env_cfg


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "speed": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_UP,
                key_decrease=Key.KEY_DOWN,
                increment=0.5,
                max_value=2.0,
                min_value=-2.0,
            ),
            "steering": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_LEFT,
                key_decrease=Key.KEY_RIGHT,
                increment=0.1,
                max_value=0.5,
                min_value=-0.5,
            ),
            "slew_hinge_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_1,
                key_decrease=Key.KEY_2,
                increment=0.3,
                max_value=0.6,
                min_value=-0.6,
            ),
            "boom_prismatic_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_3,
                key_decrease=Key.KEY_4,
                increment=0.2,
                max_value=0.4,
                min_value=-0.4,
            ),
            "stick_prismatic_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_5,
                key_decrease=Key.KEY_6,
                increment=0.25,
                max_value=0.5,
                min_value=-0.5,
            ),
            "extension_prismatic_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_7,
                key_decrease=Key.KEY_8,
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
            "grapple_grip_hinge_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F1,
                key_decrease=Key.KEY_F2,
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
            "grapple_rotate_hinge_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F3,
                key_decrease=Key.KEY_F4,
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
            # TODO: Create mapping for pair of triggers.
            "speed": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=AnalogAxis.L3_Y,
                magnitude=2.0,
            ),
            "steering": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=AnalogAxis.L3_X,
                magnitude=0.5,
                thumbstick_deadzone=0.1,
                is_inverted=True,
            ),
            # crane
            "slew_hinge_joint": JoystickControlCfg.ScalarActionHatMappingCfg(
                axis="x",
                magnitude=0.5,
            ),
            "boom_prismatic_joint": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=AnalogAxis.R3_Y,
                magnitude=0.5,
                thumbstick_deadzone=0.1,
                is_inverted=True,
            ),
            "stick_prismatic_joint": JoystickControlCfg.ScalarActionAnalogMappingCfg(
                axis=AnalogAxis.R3_X,
                magnitude=1.0,
                thumbstick_deadzone=0.1,
                is_inverted=True,
            ),
            "extension_prismatic_joint": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.L1,
                button_negative=Button.R1,
                magnitude=1.0,
            ),
            "grapple_grip_hinge_joint": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.CROSS,
                button_negative=Button.CIRCLE,
                magnitude=1.0,
            ),
            "grapple_rotate_hinge_joint": JoystickControlCfg.ScalarActionHatMappingCfg(
                axis="y",
                magnitude=1.0,
            ),
        }
    )


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str,
    show_transitions: bool = False,
):
    """Create rock capturing configuration with teleoperation support.

    Args:
        cfg: Environment configuration
        device_type: "keyboard", "joystick"

    Returns:
        Configured environment
    """

    return add_teleoperation_to_env_cfg(
        env_cfg=cfg,
        available_teleoperation_cfgs={
            "keyboard": KeyboardTeleoperationCfg,
            "joystick": JoystickTeleoperationCfg,
        },
        device_type=device_type,
        show_transitions=show_transitions,
    )
