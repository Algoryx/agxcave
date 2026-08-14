import agxSDK

from agxcave.agxenvs.ui.command_control_cfg import KeyboardCommandControlCfg
from agxcave.agxenvs.utils.configclass import configclass


@configclass
class CommandPlayCfg:
    """Keyboard bindings for policy play with manual command steering."""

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
