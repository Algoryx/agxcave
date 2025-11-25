# Viktor Wiberg | viktor.wiberg@algoryx.com

import agxSDK

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.ui.teleop_cfg import JoystickControlCfg, KeyboardControlCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg as BaseSceneDecoratorCfg
from agxcave.agxenvs.utils.teleoperation_utils import (
    create_env_cfg_with_teleoperation as _create_env_cfg_with_teleoperation,
)


class TeleopSceneDecoratorCfg(BaseSceneDecoratorCfg):
    def __init__(self):
        super().__init__(actions_to_screen=True, observations_to_screen=False)


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "speed": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_Up,
                key_negative=agxSDK.GuiEventListener.KEY_Down,
                doc="'Up'/'Down' for positive/negative",
                increment=0.5,
                max_value=2.0,
                min_value=-2.0,
            ),
            "steering": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_Left,
                key_negative=agxSDK.GuiEventListener.KEY_Right,
                doc="'Left'/'Right' for positive/negative",
                increment=0.1,
                max_value=0.5,
                min_value=-0.5,
            ),
            "slew": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="1",
                key_negative="2",
                doc="'1'/'2' for positive/negative",
                increment=0.3,
                max_value=0.6,
                min_value=-0.6,
            ),
            "boom": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="3",
                key_negative="4",
                doc="'3'/'4' for positive/negative",
                increment=0.2,
                max_value=0.4,
                min_value=-0.4,
            ),
            "stick": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="5",
                key_negative="6",
                doc="'5'/'6' for positive/negative",
                increment=0.25,
                max_value=0.5,
                min_value=-0.5,
            ),
            "extension": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive="7",
                key_negative="8",
                doc="'7'/'8' for positive/negative",
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
            "grapple_grip": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F1,
                key_negative=agxSDK.GuiEventListener.KEY_F2,
                doc="'F1'/'F2' for positive/negative",
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
            "grapple_rotate": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F3,
                key_negative=agxSDK.GuiEventListener.KEY_F4,
                doc="'F3'/'F4' for positive/negative",
                increment=0.4,
                max_value=0.8,
                min_value=-0.8,
            ),
        }
    )


@configclass
class JoystickTeleoperationCfg:
    joystick_control: JoystickControlCfg = JoystickControlCfg(
        joint_mappings={
            # base -------------------------------------------------------------
            "speed": JoystickControlCfg.JointAxisMappingCfg(
                button_positive=7,  # R2
                button_negative=6,  # L2
                doc="Vehicle speed - left stick up/down",
                max_value=2.0,
                min_value=-2.0,
            ),
            "steering": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=0,
                doc="Vehicle steering - left stick left/right",
                max_value=0.5,
                min_value=-0.5,
                deadzone=0.1,
            ),

            # crane ------------------------------------------------------------
            "slew": JoystickControlCfg.JointAxisMappingCfg(
                hat_axis="x",
                doc="Slew - D-pad left/right",
                max_value=0.5,
                min_value=-0.5,
            ),
            "boom": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=4,   # right stick up/down (depending on your pad)
                doc="Boom - right stick up/down",
                max_value=0.5,
                min_value=-0.5,
                deadzone=0.1,
            ),
            "stick": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=3,   # right stick left/right
                doc="Stick - right stick left/right",
                max_value=1.0,
                min_value=-1.0,
                deadzone=0.1,
            ),

            # extension: L1 / R1 ----------------------------------------------
            "extension": JoystickControlCfg.JointAxisMappingCfg(
                button_positive=4,  # L1
                button_negative=5,  # R1
                doc="Extension - R1/L1",
                max_value=1.0,
                min_value=-1.0,
            ),

            # grapple grip: X / O ---------------------------------------------
            "grapple_grip": JoystickControlCfg.JointAxisMappingCfg(
                button_positive=0,  # X / cross: open
                button_negative=1,  # O / circle: close
                doc="Grapple grip - X/O",
                max_value=1.0,
                min_value=-1.0,
            ),

            # grapple rotation: keep on axis or change as you like ------------
            "grapple_rotate": JoystickControlCfg.JointAxisMappingCfg(
                hat_axis="y",
                doc="Grapple rotation",
                max_value=1.0,
                min_value=-1.0,
            ),
        }
    )


def create_env_cfg_with_teleoperation(cfg, device_type: str = "joystick"):
    """Create rock capturing configuration with teleoperation support.

    Args:
        cfg: Environment configuration
        device_type: "keyboard", "joystick"

    Returns:
        Configured environment
    """

    return _create_env_cfg_with_teleoperation(
        cfg,
        KeyboardTeleoperationCfg,
        JoystickTeleoperationCfg,
        TeleopSceneDecoratorCfg,
        device_type,
    )
