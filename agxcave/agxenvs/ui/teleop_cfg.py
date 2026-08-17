from typing import Literal

from agxcave.agxenvs.utils.configclass import MISSING, configclass
from .teleop import (
    JoystickMapping,
    JoystickScalarAnalogMapping,
    JoystickScalarButtonMapping,
    JoystickScalarHatMapping,
    KeyboardMapping,
    KeyboardScalarKeyMapping,
)


@configclass
class KeyboardMappingCfg:
    """Base config for keyboard mapping."""

    class_type: type[KeyboardMapping] = KeyboardMapping

    doc: str = MISSING


@configclass
class JoystickMappingCfg:
    """Base config for joystick/gamepad mapping."""

    class_type: type[JoystickMapping] = JoystickMapping

    doc: str = MISSING


@configclass
class KeyboardControlCfg:
    """Configuration for keyboard control."""

    @configclass
    class ScalarKeyMappingCfg(KeyboardMappingCfg):
        """Configuration for mapping a pair of keys to a scalar."""

        class_type: type[KeyboardScalarKeyMapping] = KeyboardScalarKeyMapping  # pyright: ignore[reportIncompatibleVariableOverride]

        key_increase: str | int = MISSING
        key_decrease: str | int = MISSING
        # TODO: Support None for min/max to disable clambing.
        min_value: float = -1
        max_value: float = 1
        increment: float = 0.1

    scalar_mappings: dict[str, KeyboardMappingCfg] = MISSING


@configclass
class JoystickControlCfg:
    """Configuration for joystick/gamepad control."""

    @configclass
    class ScalarAnalogMappingCfg(JoystickMappingCfg):
        """Configuration for mapping a thumbstick axis or trigger to a scalar."""

        class_type: type[JoystickScalarAnalogMapping] = JoystickScalarAnalogMapping  # pyright: ignore[reportIncompatibleVariableOverride]

        axis_id: int = MISSING
        magnitude: float = 1.0
        thumbstick_deadzone: float = 0.10

    @configclass
    class ScalarHatMappingCfg(JoystickMappingCfg):
        """Configuration for mapping a D-pad axis to a scalar."""

        class_type: type[JoystickScalarHatMapping] = JoystickScalarHatMapping  # pyright: ignore[reportIncompatibleVariableOverride]

        hat_axis: Literal["x", "y"] = MISSING
        magnitude: float = 1.0

    @configclass
    class ScalarButtonMappingCfg(JoystickMappingCfg):
        """Configuration for mapping a pair of buttons to a scalar."""

        class_type: type[JoystickScalarButtonMapping] = JoystickScalarButtonMapping  # pyright: ignore[reportIncompatibleVariableOverride]

        button_positive: int = MISSING
        button_negative: int = MISSING
        magnitude: float = 1.0

    scalar_mappings: dict[str, JoystickMappingCfg] = MISSING


@configclass
class TeleopDeviceCfg:
    mode: str = "keyboard"  # "keyboard", "joystick", ...
    keyboard: KeyboardControlCfg | None = None
    joystick: JoystickControlCfg | None = None
