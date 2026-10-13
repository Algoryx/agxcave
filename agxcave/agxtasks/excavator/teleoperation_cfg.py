from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.ui.teleoperation import Button, JoystickControlCfg, Key, KeyboardControlCfg, ThumbstickAxis
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.utils.teleoperation_utils import add_teleoperation_to_env_cfg


@configclass
class KeyboardTeleoperationCfg(ConfigBase):
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "boom_left_hinge_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F1,
                key_decrease=Key.KEY_F2,
                increment=0.1,
                max_value=0.5,
                min_value=-0.5,
            ),
            "arm_hinge_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F3,
                key_decrease=Key.KEY_F4,
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "bucket_curl_hinge_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F5,
                key_decrease=Key.KEY_F6,
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "bucket_rot_hinge_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_LEFT,
                key_decrease=Key.KEY_RIGHT,
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "bucket_left_tilt_prismatic_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F7,
                key_decrease=Key.KEY_F8,
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "slew_hinge_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F9,
                key_decrease=Key.KEY_F10,
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
        }
    )


@configclass
class JoystickTeleoperationCfg(ConfigBase):
    joystick_control = JoystickControlCfg(
        action_mappings={
            "boom_left_hinge_joint": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.R3_Y,
                magnitude=1.0,
                deadzone=0.1,
                is_inverted=True,
            ),
            "arm_hinge_joint": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.L3_Y,
                magnitude=2.0,
                deadzone=0.1,
                is_inverted=True,
            ),
            "bucket_curl_hinge_joint": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.R3_X,
                magnitude=1.0,
                deadzone=0.1,
                is_inverted=True,
            ),
            "slew_hinge_joint": JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                axis=ThumbstickAxis.L3_X,
                magnitude=1.0,
                deadzone=0.1,
                is_inverted=False,
            ),
            "bucket_rot_hinge_joint": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.R1,
                button_negative=Button.L1,
                magnitude=1.0,
            ),
            "bucket_left_tilt_prismatic_joint": JoystickControlCfg.ScalarActionHatMappingCfg(
                axis="y",  # D-pad up/down for discrete control
                magnitude=0.5,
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
        RockCapturingEnvCfg: Configured environment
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
