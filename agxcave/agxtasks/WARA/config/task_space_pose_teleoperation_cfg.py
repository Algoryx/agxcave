"""Teleoperation cfg for the GoFa 12.

The joystick control is configured for a Playstation 5 controller.
This may need to be reconfigured for your specific controller and system."""

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_12_SCHUNK_EGU_60_CFG
from agxcave.agxenvs.ui.teleoperation import Button, JoystickControlCfg, Key, KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.teleoperation_utils import add_teleoperation_to_env_cfg

GOFA_GRIPPER_JOINT_NAME = GOFA_12_SCHUNK_EGU_60_CFG.joint_names[-1]


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "arm_action": KeyboardControlCfg.PoseActionMappingCfg(
                x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_2,
                    key_decrease=Key.KEY_1,
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_4,
                    key_decrease=Key.KEY_3,
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_6,
                    key_decrease=Key.KEY_5,
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                rot_x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F2,
                    key_decrease=Key.KEY_F1,
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                rot_y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F4,
                    key_decrease=Key.KEY_F3,
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                rot_z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F6,
                    key_decrease=Key.KEY_F5,
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
            ),
            GOFA_GRIPPER_JOINT_NAME: KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
                increment=2.0,
                max_value=1.0,
                min_value=-1.0,
            ),
        },
        modifier_mappings={
            "slow_motion": KeyboardControlCfg.ScaleModifierMappingCfg(
                key=Key.KEY_0,
                mode="toggle",
                scaling=0.2,
            )
        },
    )


@configclass
class JoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        action_mappings={
            "arm_action": JoystickControlCfg.PoseActionMappingCfg(
                x=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    axis=1,
                    magnitude=0.2,
                    is_inverted=True,
                ),
                y=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    axis=0,
                    magnitude=0.2,
                    is_inverted=True,
                ),
                z=JoystickControlCfg.ScalarActionButtonMappingCfg(
                    button_positive=Button.L1,
                    button_negative=Button.L2,
                    magnitude=0.2,
                ),
                rot_x=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    axis=3,
                    magnitude=0.5,
                    is_inverted=True,
                ),
                rot_y=JoystickControlCfg.ScalarActionButtonMappingCfg(
                    button_positive=Button.R1,
                    button_negative=Button.R2,
                    magnitude=1.0,
                ),
                rot_z=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    axis=4,
                    magnitude=0.5,
                    is_inverted=True,
                ),
            ),
            GOFA_GRIPPER_JOINT_NAME: JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_positive=Button.SQUARE,
                button_negative=Button.CIRCLE,
                magnitude=1.0,
                mode="toggle",
            ),
        },
        modifier_mappings={
            "slow_motion": JoystickControlCfg.ScaleModifierMappingCfg(
                button=Button.CROSS,
                mode="toggle",
                scaling=0.2,
            )
        },
    )


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str,
    show_transitions: bool = False,
):
    cfg = add_teleoperation_to_env_cfg(
        env_cfg=cfg,
        available_teleoperation_cfgs={
            "keyboard": KeyboardTeleoperationCfg,
            "joystick": JoystickTeleoperationCfg,
        },
        device_type=device_type,
        show_transitions=show_transitions,
    )

    # Override transitions settings.
    cfg.scene.scene_decorator.observations_to_screen = False
    cfg.scene.scene_decorator.rewards_to_screen = False

    return cfg
