from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@configclass
class JoystickFallbackInputMapCfg(ConfigBase):
    """Input mapping for an unsupported device."""

    button_a: int = 0
    button_b: int = 1
    button_x: int = 2
    button_y: int = 3
    button_left_shoulder: int = 4
    button_right_shoulder: int = 5
    button_back: int = 6
    button_start: int = 7
    button_guide: int = 8
    button_left_stick: int = 9
    button_right_stick: int = 10

    thumbstick_left_x: int = 0
    thumbstick_left_y: int = 1
    thumbstick_right_x: int = 3
    thumbstick_right_y: int = 4

    trigger_left: int = 2
    trigger_right: int = 5

    def __post_init__(self):
        # Ensure inputs are not reused.
        used_buttons = set()
        used_axes = set()
        for name, value in self.__dict__.items():
            if name.startswith("button_"):
                if value in used_buttons:
                    raise ValueError(f"Cannot assign fallback input {name!r}: button {value} already assigned ")
                used_buttons.add(value)
            elif name.startswith("thumbstick_"):
                if value in used_axes:
                    raise ValueError(
                        f"Cannot assign fallback input {name!r}: thumbstick/trigger axis {value} already assigned"
                    )
                used_axes.add(value)
            elif name.startswith("trigger_"):
                if value in used_axes:
                    raise ValueError(
                        f"Cannot assign fallback input {name!r}: thumbstick/trigger axis {value} already assigned"
                    )
                used_axes.add(value)
