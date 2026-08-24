from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets.GoFa.gofa import GOFA_SCHUNK_EGPC_THIN_FINGER_PAD_CFG
from agxcave.agxenvs.ui.teleoperation import joystick_buttons, JoystickControlCfg, KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.utils.teleoperation_utils import (
    create_env_cfg_with_teleoperation as _create_env_cfg_with_teleoperation,
)

GOFA_GRIPPER_JOINT_NAME = GOFA_SCHUNK_EGPC_THIN_FINGER_PAD_CFG.joint_names[-1]


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        position_mappings={
            "position": KeyboardControlCfg.PositionMappingCfg(
                doc="Position",
                x=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase="2",
                    key_decrease="1",
                    doc="'1'/'2' for x-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                y=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase="4",
                    key_decrease="3",
                    doc="'3'/'4' for y-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                z=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase="6",
                    key_decrease="5",
                    doc="'5'/'6' for z-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
            ),
        },
        scalar_mappings={
            GOFA_GRIPPER_JOINT_NAME: KeyboardControlCfg.ScalarKeyMappingCfg(
                key_increase="o",
                key_decrease="p",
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
        position_mappings={
            "position": JoystickControlCfg.PositionMappingCfg(
                doc="Position",
                x=JoystickControlCfg.ScalarAnalogMappingCfg(
                    axis_id=1,
                    doc="Left stick up/down for x-position",
                    magnitude=0.2,
                    is_inverted=True,
                ),
                y=JoystickControlCfg.ScalarAnalogMappingCfg(
                    axis_id=0,
                    doc="Left stick left/right for y-position",
                    magnitude=0.2,
                    is_inverted=True,
                ),
                z=JoystickControlCfg.ScalarButtonMappingCfg(
                    button_positive=joystick_buttons.L1,
                    button_negative=joystick_buttons.L2,
                    doc="L1/L2 for z-position",
                    magnitude=0.2,
                ),
            ),
        },
        scalar_mappings={
            GOFA_GRIPPER_JOINT_NAME: JoystickControlCfg.ScalarButtonMappingCfg(
                button_positive=joystick_buttons.SQUARE,
                button_negative=joystick_buttons.CIRCLE,
                doc="'Square'/'Circle' to open/close gripper",
                magnitude=1.0,
                is_latching=True,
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
