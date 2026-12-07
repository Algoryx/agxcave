from typing import Literal

from agxcave.agxenvs.ui.teleoperation import Button, ThumbstickAxis
from agxcave.agxenvs.ui.teleoperation.joystick.fallback_input_map_cfg import JoystickFallbackInputMapCfg
from agxcave.agxenvs.ui.teleoperation.joystick.triggers import Trigger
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
        label: str = ""
        """Short name used in the keyboard command overlay."""
        unit: str = ""
        """Optional unit displayed after the command value."""
        increment: float = 0.1
        max_value: float = 1.0
        min_value: float = -1.0

    command_term_name: str = MISSING
    command_mappings: dict[str, CommandKeyMappingCfg] = MISSING
    reset_key: str | int = "z"


@configclass
class JoystickCommandControlCfg(ConfigBase):
    """Configuration for direct joystick control of a command term."""

    @configclass
    class CommandAxisMappingCfg(ConfigBase):
        """Map one thumbstick axis directly to a command dimension."""

        index: int = MISSING
        axis: ThumbstickAxis = MISSING
        doc: str = MISSING
        deadzone: float = 0.1
        is_inverted: bool = False
        max_value: float = 1.0
        min_value: float = -1.0

    @configclass
    class CommandTriggerMappingCfg(ConfigBase):
        """Map two analog triggers directly to opposite directions of a command dimension."""

        index: int = MISSING
        trigger_positive: Trigger = MISSING
        trigger_negative: Trigger = MISSING
        doc: str = MISSING
        deadzone: float = 0.1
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
        is_yaw_inverted: bool = False
        is_pitch_inverted: bool = False

    command_term_name: str = MISSING
    command_mappings: dict[str, CommandAxisMappingCfg | CommandTriggerMappingCfg] = MISSING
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
        trigger_mappings = [
            mapping for mapping in self.command_mappings.values() if isinstance(mapping, self.CommandTriggerMappingCfg)
        ]
        if len(axis_mappings) + len(trigger_mappings) != len(self.command_mappings):
            raise TypeError("Joystick command mappings must use an axis or trigger mapping configuration.")

        axis_ids = [mapping.axis.axis_id for mapping in axis_mappings]
        for mapping in trigger_mappings:
            axis_ids.extend((mapping.trigger_positive.axis_id, mapping.trigger_negative.axis_id))
        if self.camera_control is not None:
            axis_ids.extend((self.camera_control.orbit_yaw_axis.axis_id, self.camera_control.orbit_pitch_axis.axis_id))
        if len(set(axis_ids)) != len(axis_ids):
            raise ValueError("A joystick command axis may only control one command dimension.")

        for mapping in self.command_mappings.values():
            if mapping.min_value > 0.0 or mapping.max_value < 0.0:
                raise ValueError("Direct joystick command ranges must include zero.")
