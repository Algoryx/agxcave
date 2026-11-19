"""Teleoperation cfg for the GoFa 12.

The joystick control is configured for a Playstation 5 controller.
This may need to be reconfigured for your specific controller and system."""

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_12_WARA_SCHUNK_EGU_60_CFG
from agxcave.agxenvs.ui.teleoperation import Button, JoystickControlCfg, Key, KeyboardControlCfg, ThumbstickAxis
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.utils.teleoperation_utils import add_teleoperation_to_env_cfg

GOFA_GRIPPER_JOINT_NAME = GOFA_12_WARA_SCHUNK_EGU_60_CFG.joint_names[-1]


@configclass
class KeyboardTeleoperationCfg(ConfigBase):
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "arm_action": KeyboardControlCfg.PoseActionMappingCfg(
                # tool down, its y along the base's: its x is opposite, so rot_x is negated in the "ee" tilt frame
                invert_rot_x_in_ee_frame=True,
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
class JoystickTeleoperationCfg(ConfigBase):
    joystick_control = JoystickControlCfg(
        action_mappings={
            # The action uses relative targets: a magnitude (x the action's scale 0.5) is how far ahead of
            # the measured pose the target is set each action, so it sets the speed (here up to about
            # 0.3 m/s and 45 deg/s at full stick).
            "arm_action": JoystickControlCfg.PoseActionMappingCfg(
                # tool down, its y along the base's: its x is opposite, so rot_x is negated in the "ee" tilt frame
                invert_rot_x_in_ee_frame=True,
                x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.L3_Y,
                    magnitude=0.02,
                    is_inverted=True,
                ),
                y=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.L3_X,
                    magnitude=0.02,
                    is_inverted=True,
                ),
                z=JoystickControlCfg.ScalarActionTriggerMappingCfg(
                    magnitude=0.02,
                ),
                rot_x=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.R3_X,
                    magnitude=0.05,
                ),
                rot_y=JoystickControlCfg.ScalarActionThumbstickMappingCfg(
                    axis=ThumbstickAxis.R3_Y,
                    magnitude=0.05,
                    is_inverted=True,
                ),
                rot_z=JoystickControlCfg.ScalarActionButtonMappingCfg(
                    button_positive=Button.L1,
                    button_negative=Button.R1,
                    magnitude=0.05,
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

    # Tilt about the base's axes when teleoperating (teleoperation_agent --tilt-frame overrides); the task's
    # own action, which policies use, keeps tilting about the end effector's.
    cfg.actions.arm_action.tilt_frame = "base"
    cfg.actions.arm_action.__post_init__()

    # Override transitions settings.
    cfg.scene.scene_decorator.observations_to_screen = False
    cfg.scene.scene_decorator.rewards_to_screen = False

    return cfg
