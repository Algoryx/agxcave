from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, override

from ..mapping import (
    BinaryActionMapping,
    CylindricalActionMapping,
    PoseActionMapping,
    PositionActionMapping,
    ScalarActionMapping,
    ScaleModifierMapping,
)
from .triggers import Trigger

if TYPE_CHECKING:
    from .control import JoystickMappingContext
    from .mapping_cfg import (
        JoystickBinaryActionMappingCfg,
        JoystickScalarActionButtonMappingCfg,
        JoystickScalarActionHatMappingCfg,
        JoystickScalarActionThumbstickMappingCfg,
        JoystickScalarActionTriggerMappingCfg,
        JoystickScaleModifierMappingCfg,
    )


class JoystickBinaryActionMapping(BinaryActionMapping):
    """Toggle retained +1/-1 commands with a single button."""

    cfg: JoystickBinaryActionMappingCfg
    _context: JoystickMappingContext

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()
        self._context.joystick.reserve_button(self.cfg.button, self._context.naming_convention)
        self._context.joystick.bind_button_press(self.cfg.button, self._toggle)

    @property
    @override
    def info(self) -> str:
        return f"Toggle -1/+1: {self.cfg.button.get_name(self._context.naming_convention)}"


class JoystickScalarActionThumbstickMapping(ScalarActionMapping):
    """Class for mapping a thumbstick axis to a scalar action."""

    cfg: JoystickScalarActionThumbstickMappingCfg
    _context: JoystickMappingContext

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # Ensure axis is not already in use.
        self._context.joystick.reserve_analog(self.cfg.axis, self._context.naming_convention)

    @override
    def reset(self) -> None:
        return

    @property
    @override
    def values(self) -> Sequence[float]:
        value_unscaled = self._context.joystick.read_thumbstick(self.cfg.axis)

        # Thumbsticks don't always return to zero when released, i.e. stick drift. We therefore clamp small deviations.
        if abs(value_unscaled) < self.cfg.deadzone:
            value_unscaled = 0.0

        direction = -1.0 if self.cfg.is_inverted else +1.0
        value_scaled = float(value_unscaled * direction * self.cfg.magnitude * self._context.scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        return self.cfg.axis.get_name(self._context.naming_convention)


class JoystickScalarActionTriggerMapping(ScalarActionMapping):
    """Class for mapping a trigger to a scalar action."""

    cfg: JoystickScalarActionTriggerMappingCfg
    _context: JoystickMappingContext

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # There are only two triggers on a simple gamepad.
        if self.cfg.is_right_positive:
            self.trigger_positive = Trigger.RT
            self.trigger_negative = Trigger.LT
        else:
            self.trigger_positive = Trigger.LT
            self.trigger_negative = Trigger.RT

        # Ensure triggers are not already in use.
        self._context.joystick.reserve_analog(self.trigger_positive, self._context.naming_convention)
        self._context.joystick.reserve_analog(self.trigger_negative, self._context.naming_convention)

    @override
    def reset(self) -> None:
        return

    @property
    @override
    def values(self) -> Sequence[float]:
        positive_value_unscaled = self._context.joystick.read_trigger(self.trigger_positive)
        negative_value_unscaled = self._context.joystick.read_trigger(self.trigger_negative)

        # Combine into a single output.
        value_unscaled = positive_value_unscaled - negative_value_unscaled
        value_scaled = float(value_unscaled * self.cfg.magnitude * self._context.scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        positive_name = self.trigger_positive.get_name(self._context.naming_convention)
        negative_name = self.trigger_negative.get_name(self._context.naming_convention)
        return f"{negative_name}/{positive_name}"


class JoystickScalarActionHatMapping(ScalarActionMapping):
    """Class for mapping a D-pad axis to a scalar action."""

    cfg: JoystickScalarActionHatMappingCfg
    _context: JoystickMappingContext

    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # Ensure hat is not already in use.
        self._context.joystick.reserve_hat(self.cfg.axis)

    @override
    def reset(self) -> None:
        return

    @property
    @override
    def values(self) -> Sequence[float]:
        value_unscaled = self._context.joystick.read_hat(self.cfg.axis)
        value_scaled = float(value_unscaled * self.cfg.magnitude * self._context.scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        return f"D-Pad-{self.cfg.axis}"


class JoystickScalarActionButtonMapping(ScalarActionMapping):
    """Class for mapping a pair of buttons to a scalar action."""

    cfg: JoystickScalarActionButtonMappingCfg
    _context: JoystickMappingContext

    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # Ensure buttons are not already in use.
        self._context.joystick.reserve_button(self.cfg.button_positive, self._context.naming_convention)
        self._context.joystick.reserve_button(self.cfg.button_negative, self._context.naming_convention)
        if self.cfg.mode == "toggle":
            self._context.joystick.bind_button_press(self.cfg.button_positive, lambda: self._pending_presses.append(1))
            self._context.joystick.bind_button_press(self.cfg.button_negative, lambda: self._pending_presses.append(-1))

    @override
    def reset(self) -> None:
        self._direction = 0
        self._pending_presses: list[int] = []

    @override
    def update(self) -> None:
        match self.cfg.mode:
            case "hold":
                self._direction = int(self._context.joystick.read_button(self.cfg.button_positive)) - int(
                    self._context.joystick.read_button(self.cfg.button_negative)
                )

            case "toggle":
                # Both newly pressed and still held at this update cancel out.
                # Separate taps in the same batch retain their event order.
                if (
                    1 in self._pending_presses
                    and -1 in self._pending_presses
                    and self._context.joystick.read_button(self.cfg.button_positive)
                    and self._context.joystick.read_button(self.cfg.button_negative)
                ):
                    self._direction = 0
                else:
                    for direction in self._pending_presses:
                        self._direction = 0 if self._direction == direction else direction
                self._pending_presses.clear()

            case _:
                raise ValueError(f"Unknown button mode: {self.cfg.mode}")

    @property
    @override
    def values(self) -> Sequence[float]:
        value_scaled = float(self._direction * self.cfg.magnitude * self._context.scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        positive_name = self.cfg.button_positive.get_name(self._context.naming_convention)
        negative_name = self.cfg.button_negative.get_name(self._context.naming_convention)
        return f"{negative_name}/{positive_name}"


class JoystickPositionActionMapping(PositionActionMapping):
    """Class for mapping three axes to a position action."""


class JoystickCylindricalActionMapping(CylindricalActionMapping):
    """Map three axes to a cylindrical position or velocity action."""


class JoystickPoseMapping(PoseActionMapping):
    """Class for mapping three axes to a pose action."""


class JoystickScaleModifierMapping(ScaleModifierMapping):
    """Configuration for mapping a button to a scale modifier."""

    cfg: JoystickScaleModifierMappingCfg
    _context: JoystickMappingContext

    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # Ensure button is not already in use.
        self._context.joystick.reserve_button(self.cfg.button, self._context.naming_convention)
        if self.cfg.mode == "toggle":
            self._context.joystick.bind_button_press(self.cfg.button, self._toggle)

    @override
    def update(self) -> None:
        match self.cfg.mode:
            case "hold":
                self._set_active(self._context.joystick.read_button(self.cfg.button))
            case "toggle":
                return
            case _:
                raise ValueError(f"Invalid mode: {self.cfg.mode}")

    @property
    @override
    def _input_name(self) -> str:
        return self.cfg.button.get_name(self._context.naming_convention)
