"""Teleoperation cfg for the GoFa 12.

The joystick control is configured for a Playstation 5 controller.
This may need to be reconfigured for your specific controller and system."""

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_12_WARA_SCHUNK_EGU_60_CFG
from agxcave.agxenvs.mdp.actions.actions_cfg import TaskSpacePoseActionCfg
from agxcave.agxenvs.ui.teleoperation import Button, JoystickControlCfg, Key, KeyboardControlCfg, ThumbstickAxis
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.utils.teleoperation_utils import add_teleoperation_to_env_cfg

GOFA_GRIPPER_JOINT_NAME = GOFA_12_WARA_SCHUNK_EGU_60_CFG.joint_names[-1]


def _held(increase: Key, decrease: Key, increment: float) -> KeyboardControlCfg.ScalarActionMappingCfg:
    """+increment while increase is held, -increment while decrease is (as the gamepad's sticks)."""
    return KeyboardControlCfg.ScalarActionMappingCfg(
        key_increase=increase, key_decrease=decrease, increment=increment, hold=True
    )


@configclass
class KeyboardTeleoperationCfg(ConfigBase):
    # Keys move while held, as the gamepad: I/K forward/back, J/L left/right, O/U up/down, arrows tilt
    # (as the right stick), Page Up/Page Down turn about the tool axis (as L1/R1), Y/P gripper, 0 slow mode.
    # Keys agxRender does not bind (it takes e play/pause, r step, w wireframe, f fullscreen, c camera,
    # g debug, h help, space, 1-9 scenes, F1-F12). Q, A and T are reserved by the keyboard control
    # (close, toggle teleoperation, end episode); End is the default configurable pause key.
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "arm_action": KeyboardControlCfg.PoseActionMappingCfg(
                x=_held(Key.KEY_I, Key.KEY_K, 0.02),
                y=_held(Key.KEY_J, Key.KEY_L, 0.02),
                z=_held(Key.KEY_O, Key.KEY_U, 0.02),
                rot_x=_held(Key.KEY_RIGHT, Key.KEY_LEFT, 0.05),
                rot_y=_held(Key.KEY_UP, Key.KEY_DOWN, 0.05),
                rot_z=_held(Key.KEY_PAGE_UP, Key.KEY_PAGE_DOWN, 0.05),
            ),
            GOFA_GRIPPER_JOINT_NAME: KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_Y,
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
        pause_button=Button.TRIANGLE,
        action_mappings={
            # The action uses relative targets: a magnitude (x the action's scale 0.5) is how far ahead of
            # the measured pose the target is set each action, so it sets the speed (here up to about
            # 0.3 m/s and 45 deg/s at full stick).
            "arm_action": JoystickControlCfg.PoseActionMappingCfg(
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
    # (By type, as teleoperation_agent's --tilt-frame: the cfg types actions as object.)
    for action in vars(cfg.actions).values():
        if isinstance(action, TaskSpacePoseActionCfg):
            action.tilt_frame = "base"
            action.__post_init__()

    # Override transitions settings.
    cfg.scene.scene_decorator.observations_to_screen = False
    cfg.scene.scene_decorator.rewards_to_screen = False

    return cfg
