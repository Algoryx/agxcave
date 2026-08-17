from typing import Literal

from agxcave.agxenvs.utils.configclass import MISSING, configclass


@configclass
class ScalarMappingCfg:
    doc: str = MISSING


@configclass
class KeyboardControlCfg:
    """Configuration for keyboard control."""

    @configclass
    class ScalarKeyMappingCfg(ScalarMappingCfg):
        """Configuration for mapping a pair of keys to a scalar."""

        key_positive: str | int = MISSING
        key_negative: str | int = MISSING
        # TODO: Support None for min/max to disable clambing.
        min_value: float = -1
        max_value: float = 1
        increment: float = 0.1

    scalar_mappings: dict[str, ScalarKeyMappingCfg] = MISSING


@configclass
class JoystickControlCfg:
    """Configuration for joystick/gamepad control."""

    @configclass
    class ScalarAnalogMappingCfg(ScalarMappingCfg):
        """Configuration for mapping a thumbstick axis or trigger to a scalar."""

        axis_id: int = MISSING
        magnitude: float = 1.0
        thumbstick_deadzone: float = 0.10

    @configclass
    class ScalarHatMappingCfg(ScalarMappingCfg):
        """Configuration for mapping a D-pad axis to a scalar."""

        hat_axis: Literal["x", "y"] = MISSING
        magnitude: float = 1.0

    @configclass
    class ScalarButtonMappingCfg(ScalarMappingCfg):
        """Configuration for mapping a pair of buttons to a scalar."""

        button_positive: int = MISSING
        button_negative: int = MISSING
        magnitude: float = 1.0

    scalar_mappings: dict[str, ScalarMappingCfg] = MISSING


@configclass
class TeleopDeviceCfg:
    mode: str = "keyboard"  # "keyboard", "joystick", ...
    keyboard: KeyboardControlCfg | None = None
    joystick: JoystickControlCfg | None = None
