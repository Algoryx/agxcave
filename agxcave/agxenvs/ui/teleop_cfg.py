from agxcave.agxenvs.utils.configclass import MISSING, configclass


@configclass
class KeyboardControlCfg:
    """Configuration for keyboard control."""

    @configclass
    class ScalarKeyMappingCfg:
        """Configuration for mapping a pair of keys to a scalar."""

        key_positive: str | int = MISSING
        key_negative: str | int = MISSING
        doc: str = MISSING
        increment: float = 0.1
        max_value: float = 1.0
        min_value: float = -1.0

    scalar_mappings: dict[str, ScalarKeyMappingCfg] = MISSING


@configclass
class JoystickControlCfg:
    """Configuration for joystick/gamepad control."""

    @configclass
    class ScalarAxisMappingCfg:
        # --- For Analog Stick/Trigger Control ---
        axis_id: int | None = None  # The axis number for analog control.
        deadzone: float = 0.10
        # --- For D-Pad (Hat Switch) Control ---
        hat_axis: str | None = None  # 'x' or 'y' for D-Pad control.
        increment: float = 0.05  # Step size for D-Pad.
        # ------ For buttons (R1, L1, X, O) ----
        button_positive: int | None = None
        button_negative: int | None = None
        # --- Common parameters ---
        max_value: float = 1.0
        min_value: float = -1.0
        doc: str = ""

    scalar_mappings: dict[str, ScalarAxisMappingCfg] = MISSING


@configclass
class TeleopDeviceCfg:
    mode: str = "keyboard"  # "keyboard", "joystick", ...
    keyboard: KeyboardControlCfg | None = None
    joystick: JoystickControlCfg | None = None
