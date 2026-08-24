import agxSDK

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
        pose_mappings={
            "pose": KeyboardControlCfg.PoseMappingCfg(
                doc="Position",
                pos_x=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase="2",
                    key_decrease="1",
                    doc="'1'/'2' for x-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                pos_y=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase="4",
                    key_decrease="3",
                    doc="'3'/'4' for y-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                pos_z=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase="6",
                    key_decrease="5",
                    doc="'5'/'6' for z-position",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                rot_x=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase=agxSDK.GuiEventListener.KEY_F2,
                    key_decrease=agxSDK.GuiEventListener.KEY_F1,
                    doc="'F1'/'F2' for x-rotation",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                rot_y=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase=agxSDK.GuiEventListener.KEY_F4,
                    key_decrease=agxSDK.GuiEventListener.KEY_F3,
                    doc="'F3'/'F4' for y-rotation",
                    increment=0.05,
                    max_value=None,
                    min_value=None,
                ),
                rot_z=KeyboardControlCfg.ScalarKeyMappingCfg(
                    key_increase=agxSDK.GuiEventListener.KEY_F6,
                    key_decrease=agxSDK.GuiEventListener.KEY_F5,
                    doc="'F5'/'F6' for z-rotation",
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
        modifier_mappings={
            "slow_motion": KeyboardControlCfg.ScaleModifierKeyMappingCfg(
                key="0",
                doc="'0' (zero) to toggle slow motion",
                mode="toggle",
                scaling=0.2,
            )
        },
    )


@configclass
class JoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        pose_mappings={
            "pose": JoystickControlCfg.PoseMappingCfg(
                doc="Position",
                pos_x=JoystickControlCfg.ScalarAnalogMappingCfg(
                    axis_id=1,
                    doc="Left stick up/down for x-position",
                    magnitude=0.2,
                    is_inverted=True,
                ),
                pos_y=JoystickControlCfg.ScalarAnalogMappingCfg(
                    axis_id=0,
                    doc="Left stick left/right for y-position",
                    magnitude=0.2,
                    is_inverted=True,
                ),
                pos_z=JoystickControlCfg.ScalarButtonMappingCfg(
                    button_positive=joystick_buttons.L1,
                    button_negative=joystick_buttons.L2,
                    doc="L1/L2 for z-position",
                    magnitude=0.2,
                ),
                rot_x=JoystickControlCfg.ScalarAnalogMappingCfg(
                    axis_id=3,
                    doc="Right stick up/down for x-rotation",
                    magnitude=0.5,
                    is_inverted=True,
                ),
                rot_y=JoystickControlCfg.ScalarButtonMappingCfg(
                    button_positive=joystick_buttons.R1,
                    button_negative=joystick_buttons.R2,
                    doc="R1/R2 for y-rotation",
                    magnitude=1.0,
                ),
                rot_z=JoystickControlCfg.ScalarAnalogMappingCfg(
                    axis_id=4,
                    doc="Right stick up/down for z-rotation",
                    magnitude=0.5,
                    is_inverted=True,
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
        modifier_mappings={
            "slow_motion": JoystickControlCfg.ScaleModifierButtonMappingCfg(
                button=joystick_buttons.CROSS,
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
