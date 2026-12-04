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
    """Select and retain +1/-1 with separate buttons, ignoring scale modifiers."""

    cfg: JoystickBinaryActionMappingCfg
    _context: JoystickMappingContext

    @override
    def _initialize_impl(self) -> None:
        self._context.joystick.reserve_button(self.cfg.button_positive, self._context.naming_convention)
        self._context.joystick.reserve_button(self.cfg.button_negative, self._context.naming_convention)

    @property
    @override
    def values(self) -> Sequence[float]:
        self._set_inputs(
            positive=self._context.joystick.read_button(self.cfg.button_positive),
            negative=self._context.joystick.read_button(self.cfg.button_negative),
        )
        return super().values

    @property
    @override
    def info(self) -> str:
        positive = self.cfg.button_positive.get_name(self._context.naming_convention)
        negative = self.cfg.button_negative.get_name(self._context.naming_convention)
        return f"-1: {negative}, +1: {positive}"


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

    @override
    def reset(self) -> None:
        self._is_positive_active = False
        self._is_negative_active = False
        self._was_positive_pressed = False
        self._was_negative_pressed = False

    @property
    @override
    def values(self) -> Sequence[float]:
        is_positive_pressed = self._context.joystick.read_button(self.cfg.button_positive)
        is_negative_pressed = self._context.joystick.read_button(self.cfg.button_negative)

        match self.cfg.mode:
            case "hold":
                self._is_positive_active = is_positive_pressed
                self._is_negative_active = is_negative_pressed

            case "toggle":
                should_toggle_positive = is_positive_pressed and not self._was_positive_pressed
                should_toggle_negative = is_negative_pressed and not self._was_negative_pressed

                # Toggling both cancels them both out.
                if should_toggle_positive and should_toggle_negative:
                    self._is_positive_active = False
                    self._is_negative_active = False
                # Toggling one cancels the other.
                elif should_toggle_positive:
                    self._is_positive_active = not self._is_positive_active
                    self._is_negative_active = False
                elif should_toggle_negative:
                    self._is_negative_active = not self._is_negative_active
                    self._is_positive_active = False

                self._was_positive_pressed = is_positive_pressed
                self._was_negative_pressed = is_negative_pressed

            case _:
                raise ValueError(f"Unknown button mode: {self.cfg.mode}")

        # +1 if positive pressed, -1 if negative pressed, 0 if none/both
        value_unscaled = float(self._is_positive_active) - float(self._is_negative_active)
        value_scaled = float(value_unscaled * self.cfg.magnitude * self._context.scaling)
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

    @override
    def update(self) -> None:
        is_pressed = self._context.joystick.read_button(self.cfg.button)
        self._update(is_pressed)

    @property
    @override
    def _input_name(self) -> str:
        return self.cfg.button.get_name(self._context.naming_convention)
