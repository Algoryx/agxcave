# Karam Daaboul | daaboul@fzi.de

import agxSDK

from agxcave.agxtasks.excavator.rock_capturing.rock_capturing_cfg import RockCapturingEnvCfg
from agxcave.agxenvs.ui.teleop_cfg import JoystickControlCfg, KeyboardControlCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg

@configclass
class JoystickCfg:
    joytick_control = JoystickControlCfg(
        joint_mappings={
            "Boom": JoystickControlCfg.JointAxisMappingCfg(
                axis_id   = 1,
                doc       = "Boom – left stick up/down",
                max_value = 0.5,
                min_value = -0.5,
                deadzone  = 0.1,
            ),
            "Arm": JoystickControlCfg.JointAxisMappingCfg(
                axis_id   = 0,
                doc       = "Arm – left stick left/right",
                max_value = 1.0,
                min_value = -1.0,
                deadzone  = 0.1,
            ),
            "Bucket": JoystickControlCfg.JointAxisMappingCfg(
                axis_id   = 4,        # change to 5 if your pad reports RT on axis 5
                doc       = "Bucket curl – RT",
                max_value = 1.0,
                min_value = -1.0,      # trigger is one-sided
                deadzone  = 0.1,
            ),
            "Bucket_rot": JoystickControlCfg.JointAxisMappingCfg(
                axis_id   = 3,
                doc       = "Bucket rotate – right stick left/right",
                max_value = 1.0,
                min_value = -1.0,
                deadzone  = 0.25,
            ),
            "Bucket_tilt": JoystickControlCfg.JointAxisMappingCfg(
                hat_axis  = 'y',      # up = +1 , down = –1  (or the opposite on some pads)
                max_value = 0.5,
                min_value = -0.5,
                doc       = "Bucket tilt – D-Pad up/down",
            ),
        }
    )


@configclass
class KeyboardCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "Boom": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F1,
                key_negative=agxSDK.GuiEventListener.KEY_F2,
                doc="'F1'/'F2' for positive/negative",
                increment=0.1,
                max_value=0.5,
                min_value=-0.5,
            ),
            "Arm": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F3,
                key_negative=agxSDK.GuiEventListener.KEY_F4,
                doc="'F3'/'F4' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "Bucket": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_F5,
                key_negative=agxSDK.GuiEventListener.KEY_F6,
                doc="'F5'/'F6' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "Bucket_rot": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_Left,
                key_negative=agxSDK.GuiEventListener.KEY_Right,
                doc="'Left arrow'/'Right arrow' for positive/negative",
                increment=0.1,
                max_value=1.0,
                min_value=-1.0,
            ),
            "Bucket_tilt": KeyboardControlCfg.JointKeyMappingCfg(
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
class SceneDecoratorCfg:
    scene_decorator = SceneDecoratorCfg(
        actions_to_screen=True, 
        observations_to_screen=True
        )

@configclass
class RockCapturingKeyboardCfg(RockCapturingEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # reduce action scale
        self.teleoperation = KeyboardCfg()
        self.scene.scene_decorator = SceneDecoratorCfg()


@configclass
class RockCapturingJoystickCfg(RockCapturingEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # reduce action scale
        self.teleoperation = JoystickCfg()
        self.scene.scene_decorator = SceneDecoratorCfg()

