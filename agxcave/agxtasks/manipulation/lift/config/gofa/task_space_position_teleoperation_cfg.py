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
            "arm_action": KeyboardControlCfg.PositionActionMappingCfg(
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
    )


@configclass
class JoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        action_mappings={
            "arm_action": JoystickControlCfg.PositionActionMappingCfg(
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
            ),
            GOFA_GRIPPER_JOINT_NAME: JoystickControlCfg.ScalarActionButtonMappingCfg(
                button_increase=Button.SQUARE,
                button_decrease=Button.CIRCLE,
                doc="'Square'/'Circle' to open/close gripper",
                magnitude=1.0,
                mode="toggle",
            ),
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
