import agxSDK

from agxcave.agxenvs.ui.command_control_cfg import KeyboardCommandControlCfg, JoystickCommandControlCfg
from agxcave.agxenvs.ui.teleoperation import Button, ThumbstickAxis
from agxcave.agxenvs.ui.teleoperation.joystick.fallback_input_map_cfg import JoystickFallbackInputMapCfg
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
                increment=0.1,
                min_value=-1.0,
                max_value=2.0,
            ),
            "lin_vel_y": KeyboardCommandControlCfg.CommandKeyMappingCfg(
                index=1,
                key_positive="a",
                key_negative="d",
                doc="a/d: increase/decrease lateral velocity",
                increment=0.1,
                min_value=-0.5,
                max_value=0.5,
            ),
            "ang_vel_z": KeyboardCommandControlCfg.CommandKeyMappingCfg(
                index=2,
                key_positive=agxSDK.GuiEventListener.KEY_Left,
                key_negative=agxSDK.GuiEventListener.KEY_Right,
                doc="Left/Right: increase/decrease yaw velocity",
                increment=0.1,
                min_value=-1.0,
                max_value=1.0,
            ),
        },
        reset_key="z",
    )

    joystick_command_control = JoystickCommandControlCfg(
        command_term_name="base_velocity",
        # SDL reports stick-up as negative, while positive lateral H1 commands
        # mean leftward motion. Invert the stick axes so physical directions
        # remain intuitive: stick up/right commands forward/right.
        command_mappings={
            "lin_vel_x": JoystickCommandControlCfg.CommandAxisMappingCfg(
                index=0,
                axis=ThumbstickAxis.L3_Y,
                doc="L3 up/down: adjust forward/backward velocity",
                rate=1.5,
                min_value=-1.0,
                max_value=2.0,
                is_inverted=True,
            ),
            "lin_vel_y": JoystickCommandControlCfg.CommandAxisMappingCfg(
                index=1,
                axis=ThumbstickAxis.L3_X,
                doc="L3 left/right: adjust lateral velocity",
                rate=0.75,
                min_value=-0.5,
                max_value=0.5,
                is_inverted=True,
            ),
            "ang_vel_z": JoystickCommandControlCfg.CommandButtonMappingCfg(
                index=2,
                button_positive=Button.L1,
                button_negative=Button.R1,
                doc="L1/R1: adjust left/right yaw velocity",
                rate=1.5,
                min_value=-1.0,
                max_value=1.0,
            ),
        },
        camera_control=JoystickCommandControlCfg.CameraControlCfg(
            orbit_rate=3.0,
            is_pitch_inverted=True,
        ),
        reset_button=Button.CROSS,
        # Standard lower-level joystick indices for controllers SDL does not
        # recognize as game controllers. Override this map if a device reports
        # a different physical layout.
        fallback_input_map=JoystickFallbackInputMapCfg(),
    )
