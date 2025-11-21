# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

import agxSDK

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.ui.teleop_cfg import JoystickControlCfg, KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg as BaseSceneDecoratorCfg
from agxcave.agxenvs.utils.teleoperation_utils import (
    create_env_cfg_with_teleoperation as _create_env_cfg_with_teleoperation,
)


class TeleopSceneDecoratorCfg(BaseSceneDecoratorCfg):
    def __init__(self):
        super().__init__(
            actions_to_screen=True, observations_to_screen=True, rewards_to_screen=True
        )


@configclass
class KeyboardTeleoperationCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "boom": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F1,
                key_negative=agxSDK.GuiEventListener.KEY_F2,
                doc="'F1'/'F2' for positive/negative",
                increment=0.1,
                max_value=0.5,
                min_value=-0.5,
            ),
            "arm": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F3,
                key_negative=agxSDK.GuiEventListener.KEY_F4,
                doc="'F3'/'F4' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "bucket_curl": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F5,
                key_negative=agxSDK.GuiEventListener.KEY_F6,
                doc="'F5'/'F6' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "bucket_rot": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_Left,
                key_negative=agxSDK.GuiEventListener.KEY_Right,
                doc="'Left arrow'/'Right arrow' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "bucket_tilt": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F7,
                key_negative=agxSDK.GuiEventListener.KEY_F8,
                doc="'F7'/'F8' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
        }
    )


@configclass
class JoystickTeleoperationCfg:
    joystick_control = JoystickControlCfg(
        joint_mappings={
            "boom": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=1,
                doc="Boom - left stick up/down",
                max_value=0.5,
                min_value=-0.5,
                deadzone=0.1,
            ),
            "arm": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=0,
                doc="Arm - left stick left/right",
                max_value=1.0,
                min_value=-1.0,
                deadzone=0.1,
            ),
            "bucket_curl": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=4,  # change to 5 if your pad reports RT on axis 5
                doc="Bucket curl - RT",
                max_value=1.0,
                min_value=-1.0,  # trigger is one-sided
                deadzone=0.1,
            ),
            "bucket_rot": JoystickControlCfg.JointAxisMappingCfg(
                axis_id=3,  # right stick left/right
                doc="Bucket rotation - right stick left/right",
                max_value=1.0,
                min_value=-1.0,
                deadzone=0.1,
            ),
            "bucket_tilt": JoystickControlCfg.JointAxisMappingCfg(
                hat_axis="y",  # D-pad up/down for discrete control
                doc="Bucket tilt - D-pad up/down",
                max_value=0.5,
                min_value=-0.5,
            ),
        }
    )


def create_env_cfg_with_teleoperation(cfg: ManagerBasedEnvCfg, device_type: str = "joystick"):
    """Create rock capturing configuration with teleoperation support.

    Args:
        cfg: Environment configuration
        device_type: "keyboard", "joystick"

    Returns:
        RockCapturingEnvCfg: Configured environment
    """

    return _create_env_cfg_with_teleoperation(
        cfg,
        KeyboardTeleoperationCfg,
        JoystickTeleoperationCfg,
        TeleopSceneDecoratorCfg,
        device_type,
    )
