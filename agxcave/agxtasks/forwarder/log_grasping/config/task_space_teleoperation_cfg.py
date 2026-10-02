"""Teleoperation mappings for the forwarder task-space log-grasping task."""

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.ui.teleoperation import Button, JoystickControlCfg, Key, KeyboardControlCfg, ThumbstickAxis
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.teleoperation_utils import add_teleoperation_to_env_cfg


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "task_space_actions": KeyboardControlCfg.PositionActionMappingCfg(
                x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_2,
                    key_decrease=Key.KEY_1,
                    increment=0.5,
                    max_value=None,
                    min_value=None,
                ),
                y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_4,
                    key_decrease=Key.KEY_3,
                    increment=0.5,
                    max_value=None,
                    min_value=None,
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_6,
                    key_decrease=Key.KEY_5,
                    increment=0.5,
                    max_value=None,
                    min_value=None,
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


@configclass
class JoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        action_mappings={
            "task_space_actions": JoystickControlCfg.PositionActionMappingCfg(
                x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.L3_X,
                    magnitude=5.0,
                    deadzone=0.2,
                    is_inverted=False,
                ),
                y=JoystickControlCfg.ScalarActionTriggerMappingCfg(
                    magnitude=5.0,
                ),
                z=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.L3_Y,
                    magnitude=5.0,
                    deadzone=0.2,
                    is_inverted=False,
                ),
            ),
            "grapple_grip_hinge_joint": JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.SQUARE,
                button_negative=Button.CIRCLE,
                magnitude=1.0,
            ),
            "grapple_rotate_hinge_joint": JoystickControlCfg.ScalarActionHatMappingCfg(
                axis="y",
                magnitude=1.0,
            ),
        },
    )


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str,
    show_transitions: bool = False,
):
    """Attach keyboard or joystick teleoperation to the task-space environment."""
    cfg = add_teleoperation_to_env_cfg(
        env_cfg=cfg,
        available_teleoperation_cfgs={
            "keyboard": KeyboardTeleoperationCfg,
            "joystick": JoystickTeleoperationCfg,
        },
        device_type=device_type,
        show_transitions=show_transitions,
    )
    cfg.scene.scene_decorator.observations_to_screen = False
    cfg.scene.scene_decorator.rewards_to_screen = False
    return cfg
