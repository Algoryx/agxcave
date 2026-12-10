import agxSDK

from agxcave.agxenvs.ui.command_control_cfg import JoystickCommandControlCfg, KeyboardCommandControlCfg
from agxcave.agxenvs.ui.teleoperation import Button, ThumbstickAxis
from agxcave.agxenvs.ui.teleoperation.joystick.fallback_input_map_cfg import JoystickFallbackInputMapCfg
from agxcave.agxenvs.ui.teleoperation.joystick.triggers import Trigger
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class CommandPlayCfg:
    """Manual command bindings for policy play."""

    keyboard_command_control = KeyboardCommandControlCfg(
        command_term_name="base_velocity",
        command_mappings={
            "lin_vel_x": KeyboardCommandControlCfg.CommandKeyMappingCfg(
                index=0,
                key_positive=agxSDK.GuiEventListener.KEY_Up,
                key_negative=agxSDK.GuiEventListener.KEY_Down,
                doc="Up/Down: increase/decrease forward velocity",
                label="Forward",
                unit="m/s",
                increment=0.1,
                min_value=-1.0,
                max_value=2.0,
            ),
            "lin_vel_y": KeyboardCommandControlCfg.CommandKeyMappingCfg(
                index=1,
                key_positive="a",
                key_negative="d",
                doc="a/d: increase/decrease lateral velocity",
                label="Sideways",
                unit="m/s",
                increment=0.1,
                min_value=-0.5,
                max_value=0.5,
            ),
            "ang_vel_z": KeyboardCommandControlCfg.CommandKeyMappingCfg(
                index=2,
                key_positive=agxSDK.GuiEventListener.KEY_Left,
                key_negative=agxSDK.GuiEventListener.KEY_Right,
                doc="Left/Right: increase/decrease yaw velocity",
                label="Turn",
                unit="rad/s",
                increment=0.1,
                min_value=-1.0,
                max_value=1.0,
            ),
        },
        reset_key="x",
    )

    joystick_command_control = JoystickCommandControlCfg(
        command_term_name="base_velocity",
        # SDL reports stick-up/left as negative, while positive H1 yaw and
        # lateral commands mean leftward motion. Invert stick axes so their
        # physical directions remain intuitive.
        command_mappings={
            "lin_vel_x": JoystickCommandControlCfg.CommandAxisMappingCfg(
                index=0,
                axis=ThumbstickAxis.L3_Y,
                doc="L3 up/down: set forward/backward velocity",
                min_value=-1.0,
                max_value=2.0,
                is_inverted=True,
                deadzone=0.15,
            ),
            "lin_vel_y": JoystickCommandControlCfg.CommandTriggerMappingCfg(
                index=1,
                trigger_positive=Trigger.L2,
                trigger_negative=Trigger.R2,
                doc="L2/R2: set left/right lateral velocity",
                min_value=-0.5,
                max_value=0.5,
                deadzone=0.05,
            ),
            "ang_vel_z": JoystickCommandControlCfg.CommandAxisMappingCfg(
                index=2,
                axis=ThumbstickAxis.L3_X,
                doc="L3 left/right: set left/right yaw velocity",
                min_value=-1.0,
                max_value=1.0,
                is_inverted=True,
                deadzone=0.15,
            ),
        },
        camera_control=JoystickCommandControlCfg.CameraControlCfg(
            orbit_rate=3.0,
            deadzone=0.15,
            is_yaw_inverted=True,
        ),
        reset_button=Button.CROSS,
        # Standard lower-level joystick indices for controllers SDL does not
        # recognize as game controllers. Override this map if a device reports
        # a different physical layout.
        fallback_input_map=JoystickFallbackInputMapCfg(),
    )
