from typing import Literal

from agxcave.agxenvs.ui.teleoperation import Button, ThumbstickAxis
from agxcave.agxenvs.ui.teleoperation.joystick.fallback_input_map_cfg import JoystickFallbackInputMapCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass


@configclass
class KeyboardCommandControlCfg(ConfigBase):
    """Configuration for incremental keyboard control of a command term."""

    @configclass
    class CommandKeyMappingCfg(ConfigBase):
        """Configuration for a single command dimension mapping."""

        index: int = MISSING
        key_positive: str | int = MISSING
        key_negative: str | int = MISSING
        doc: str = MISSING
        increment: float = 0.1
        max_value: float = 1.0
        min_value: float = -1.0

    command_term_name: str = MISSING
    command_mappings: dict[str, CommandKeyMappingCfg] = MISSING
    reset_key: str | int = "z"


@configclass
class JoystickCommandControlCfg(ConfigBase):
    """Configuration for rate-based joystick control of a command term."""

    @configclass
    class CommandAxisMappingCfg(ConfigBase):
        """Map one thumbstick axis to the rate of change of a command dimension."""

        index: int = MISSING
        axis: ThumbstickAxis = MISSING
        doc: str = MISSING
        rate: float = 1.0
        deadzone: float = 0.1
        is_inverted: bool = False
        max_value: float = 1.0
        min_value: float = -1.0

    @configclass
    class CommandButtonMappingCfg(ConfigBase):
        """Map two buttons to opposite rates of change of a command dimension."""

        index: int = MISSING
        button_positive: Button = MISSING
        button_negative: Button = MISSING
        doc: str = MISSING
        rate: float = 1.0
        max_value: float = 1.0
        min_value: float = -1.0

    @configclass
    class CameraControlCfg(ConfigBase):
        """Map joystick inputs to an interactive orbit camera."""

        orbit_yaw_axis: ThumbstickAxis = ThumbstickAxis.R3_X
        orbit_pitch_axis: ThumbstickAxis = ThumbstickAxis.R3_Y
        zoom_hat_axis: Literal["x", "y"] = "y"
        orbit_rate: float = 1.5
        zoom_rate: float = 1.5
        deadzone: float = 0.1
        is_pitch_inverted: bool = False

    command_term_name: str = MISSING
    command_mappings: dict[str, CommandAxisMappingCfg | CommandButtonMappingCfg] = MISSING
    camera_control: CameraControlCfg | None = None
    reset_button: Button = Button.CROSS
    pause_button: Button = Button.SQUARE
    single_step_button: Button = Button.TRIANGLE
    joystick_naming_convention: Literal["Xbox 360", "Xbox Series X", "Playstation 4", "Playstation 5"] = "Playstation 5"
    fallback_input_map: JoystickFallbackInputMapCfg | None = None

    def __post_init__(self):
        axis_mappings = [
            mapping for mapping in self.command_mappings.values() if isinstance(mapping, self.CommandAxisMappingCfg)
        ]
        button_mappings = [
            mapping for mapping in self.command_mappings.values() if isinstance(mapping, self.CommandButtonMappingCfg)
        ]
        if len(axis_mappings) + len(button_mappings) != len(self.command_mappings):
            raise TypeError("Joystick command mappings must use an axis or button mapping configuration.")

        axes = [mapping.axis for mapping in axis_mappings]
        if self.camera_control is not None:
            axes.extend((self.camera_control.orbit_yaw_axis, self.camera_control.orbit_pitch_axis))
        if len(set(axes)) != len(axes):
            raise ValueError("A joystick command axis may only control one command dimension.")

        buttons = [self.reset_button, self.pause_button, self.single_step_button]
        for mapping in button_mappings:
            buttons.extend((mapping.button_positive, mapping.button_negative))
        if len(set(buttons)) != len(buttons):
            raise ValueError("A joystick command button may only control one command dimension or viewer action.")
