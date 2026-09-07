from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_SCHUNK_EGPC_THIN_FINGER_PAD_CFG
from agxcave.agxenvs.ui.teleoperation import Button, JoystickControlCfg, Key, KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.teleoperation_utils import (
    create_env_cfg_with_teleoperation as _create_env_cfg_with_teleoperation,
)

GOFA_GRIPPER_JOINT_NAME = GOFA_SCHUNK_EGPC_THIN_FINGER_PAD_CFG.joint_names[-1]


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        action_mappings={
            "arm_action": KeyboardControlCfg.PoseActionMappingCfg(
                doc="Position",
                x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_2,
                    key_decrease=Key.KEY_1,
                    doc="'1'/'2' for x-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_4,
                    key_decrease=Key.KEY_3,
                    doc="'3'/'4' for y-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_6,
                    key_decrease=Key.KEY_5,
                    doc="'5'/'6' for z-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                rot_x=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F2,
                    key_decrease=Key.KEY_F1,
                    doc="'F1'/'F2' for x-rotation",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                rot_y=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F4,
                    key_decrease=Key.KEY_F3,
                    doc="'F3'/'F4' for y-rotation",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                rot_z=KeyboardControlCfg.ScalarActionMappingCfg(
                    key_increase=Key.KEY_F6,
                    key_decrease=Key.KEY_F5,
                    doc="'F5'/'F6' for z-rotation",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
            ),
            GOFA_GRIPPER_JOINT_NAME: KeyboardControlCfg.ScalarActionMappingCfg(
                key_increase=Key.KEY_O,
                key_decrease=Key.KEY_P,
                doc="'o'/'p' to open/close gripper",
                increment=2.0,
                max_value=1.0,
                min_value=-1.0,
            ),
        },
        modifier_mappings={
            "slow_motion": KeyboardControlCfg.ScaleModifierMappingCfg(
                key=Key.KEY_0,
                doc="'0' (zero) to toggle slow motion",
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
                doc="Position",
                x=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    axis=1,
                    doc="Left stick up/down for x-position",
                    magnitude=0.2,
                    is_inverted=True,
                ),
                y=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    axis=0,
                    doc="Left stick left/right for y-position",
                    magnitude=0.2,
                    is_inverted=True,
                ),
                z=JoystickControlCfg.ScalarActionButtonMappingCfg(
                    button_increase=Button.L1,
                    button_decrease=Button.L2,
                    doc="L1/L2 for z-position",
                    magnitude=0.2,
                ),
                rot_x=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    axis=3,
                    doc="Right stick up/down for x-rotation",
                    magnitude=0.5,
                    is_inverted=True,
                ),
                rot_y=JoystickControlCfg.ScalarActionButtonMappingCfg(
                    button_increase=Button.R1,
                    button_decrease=Button.R2,
                    doc="R1/R2 for y-rotation",
                    magnitude=1.0,
                ),
                rot_z=JoystickControlCfg.ScalarActionAnalogMappingCfg(
                    axis=4,
                    doc="Right stick up/down for z-rotation",
                    magnitude=0.5,
                    is_inverted=True,
                ),
            ),
            GOFA_GRIPPER_JOINT_NAME: JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_increase=Button.SQUARE,
                button_decrease=Button.CIRCLE,
                doc="'Square'/'Circle' to open/close gripper",
                magnitude=1.0,
                mode="toggle",
            ),
        },
        modifier_mappings={
            "slow_motion": JoystickControlCfg.ScaleModifierMappingCfg(
                button=Button.CROSS,
                doc="'Cross' to toggle slow motion",
                mode="toggle",
                scaling=0.2,
            )
        },
    )


def create_env_cfg_with_teleoperation(
    cfg: ManagerBasedEnvCfg,
    device_type: str = "joystick",
    show_transitions: bool = False,
):
    _create_env_cfg_with_teleoperation(
        cfg,
        KeyboardTeleoperationCfg,
        JoystickTeleoperationCfg,
        device_type,
        show_transitions,
    )

    cfg.scene.scene_decorator.observations_to_screen = False
    cfg.scene.scene_decorator.rewards_to_screen = False

    return cfg
