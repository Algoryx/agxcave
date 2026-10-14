"""Joystick teleoperation mappings for cylindrical forwarder task-space control."""

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.ui.teleoperation import (
    Button,
    JoystickControlCfg,
    Key,
    KeyboardControlCfg,
    ThumbstickAxis,
)
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.teleoperation_utils import add_teleoperation_to_env_cfg


@configclass
class JoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        action_mappings={
            "task_space_actions": JoystickControlCfg.CylindricalVelocityActionMappingCfg(
                r=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.L3_X,
                    magnitude=1.0,
                    deadzone=0.2,
                    is_inverted=False,
                ),
                theta=JoystickControlCfg.ScalarActionTriggerMappingCfg(magnitude=1.0),
                z=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.L3_Y,
                    magnitude=1.0,
                    deadzone=0.2,
                    is_inverted=False,
                ),
            ),
            "grapple_grip_hinge_joint": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.CIRCLE,
                button_negative=Button.SQUARE,
                magnitude=1.0,
            ),
            "grapple_rotate_hinge_joint": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.R1,
                button_negative=Button.L1,
                magnitude=1.0,
            ),
        },
    )


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "task_space_actions": KeyboardControlCfg.CylindricalVelocityActionMappingCfg(
                r=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_2,
                    key_decrease=Key.KEY_1,
                    increment=0.25,
                    max_value=1.0,
                    min_value=-1.0,
                ),
                theta=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_4,
                    key_decrease=Key.KEY_3,
                    increment=0.25,
                    max_value=1.0,
                    min_value=-1.0,
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_6,
                    key_decrease=Key.KEY_5,
                    increment=0.25,
                    max_value=1.0,
                    min_value=-1.0,
                ),
            ),
            "grapple_grip_hinge_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F2,
                key_decrease=Key.KEY_F1,
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
            "grapple_rotate_hinge_joint": KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_F4,
                key_decrease=Key.KEY_F3,
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
        },
    )


def create_env_cfg_with_teleoperation(cfg: ManagerBasedEnvCfg, device_type: str, show_transitions: bool = False):
    """Attach keyboard or joystick teleoperation to the cylindrical task-space environment."""
    return add_teleoperation_to_env_cfg(
        env_cfg=cfg,
        available_teleoperation_cfgs={
            "keyboard": KeyboardTeleoperationCfg,
            "joystick": JoystickTeleoperationCfg,
        },
        device_type=device_type,
        show_transitions=show_transitions,
    )
