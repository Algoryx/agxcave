from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, override

import numpy as np


from ..mapping import PoseActionMapping, PositionActionMapping, ScalarActionMapping, ScaleModifierMapping

if TYPE_CHECKING:
    from .control import JoystickMappingContext  # noqa: F401 - referenced by generic base forward references
    from .mapping_cfg import (  # noqa: F401 - referenced by generic base forward references
        JoystickPoseActionMappingCfg,
        JoystickPositionActionMappingCfg,
        JoystickScalarActionAnalogMappingCfg,
        JoystickScalarActionButtonMappingCfg,
        JoystickScalarActionHatMappingCfg,
        JoystickScaleModifierMappingCfg,
    )

# Only import pygame if Joystick is actually used for faster load time and to remove duplicate SDLApplication on macos
_pygame = None


def _load_pygame():
    global _pygame
    if _pygame is None:
        import pygame

        _pygame = pygame
    return _pygame


class JoystickMappingMixin:
    """Mixin for joystick/gamepad mapping.

    Inherit from this before other teleoperation classes.

    Ensures joystick backend is initialized before use.
    """

    def __init__(self, *args, **kwargs) -> None:
        pygame = _load_pygame()
        # It is safe to initialize pygame multiple times.
        pygame.init()

        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No joystick detected. Please connect a controller.")
        self._joystick = pygame.joystick.Joystick(0)

        # Ensure joystick info is up-to-date before initializing mappings.
        pygame.event.pump()

        # Pass along arguments to other inherited classes.
        super().__init__(*args, **kwargs)


class JoystickScalarActionAnalogMapping(
    JoystickMappingMixin, ScalarActionMapping["JoystickScalarActionAnalogMappingCfg", "JoystickMappingContext"]
):
    """Class for mapping a thumbstick axis or trigger to a scalar action."""

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # Ensure axis is not already in use.
        self._context.reserve_axis(self.cfg.axis)

        # XXX: Identify trigger by resting position. Assumes trigger is not held on start.
        self._is_trigger = self._joystick.get_axis(self.cfg.axis) < -0.9

    @override
    def reset(self) -> None:
        return

    @property
    @override
    def values(self) -> Sequence[float]:
        value_unscaled = self._joystick.get_axis(self.cfg.axis)

        if self._is_trigger:
            # Triggers range from -1.0 unpressed to 1.0 pressed. Remap to range [0.0, 1.0].
            value_unscaled = np.interp(value_unscaled, [-1.0, 1.0], [0.0, 1.0])
        else:
            # Thumbsticks don't always return to zero when released. Ignore too small deviations.
            if abs(value_unscaled) < self.cfg.thumbstick_deadzone:
                value_unscaled = 0.0

        direction = -1.0 if self.cfg.is_inverted else +1.0
        value_scaled = float(value_unscaled * direction * self.cfg.magnitude * self._context.scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        return f"Analog {self.cfg.axis}"


class JoystickScalarActionHatMapping(
    JoystickMappingMixin, ScalarActionMapping["JoystickScalarActionHatMappingCfg", "JoystickMappingContext"]
):
    """Class for mapping a D-pad axis to a scalar action."""

    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # Ensure hat is not already in use.
        self._context.reserve_hat(self.cfg.axis)

        self._hat_index = 0 if self.cfg.axis == "x" else 1

    @override
    def reset(self) -> None:
        return

    @property
    @override
    def values(self) -> Sequence[float]:
        hat = self._joystick.get_hat(0)
        value_unscaled = hat[self._hat_index]
        value_scaled = float(value_unscaled * self.cfg.magnitude * self._context.scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        return f"D-Pad {self.cfg.axis}"


class JoystickScalarActionButtonMapping(
    JoystickMappingMixin, ScalarActionMapping["JoystickScalarActionButtonMappingCfg", "JoystickMappingContext"]
):
    """Class for mapping a pair of buttons to a scalar action."""

    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # Ensure buttons are not already in use.
        self._context.reserve_button(self.cfg.button_positive)
        self._context.reserve_button(self.cfg.button_negative)

    @override
    def reset(self) -> None:
        self._is_positive_active = False
        self._is_negative_active = False
        self._was_positive_pressed = False
        self._was_negative_pressed = False

    @property
    @override
    def values(self) -> Sequence[float]:
        is_positive_pressed = self._joystick.get_button(self.cfg.button_positive)
        is_negative_pressed = self._joystick.get_button(self.cfg.button_negative)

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
        positive_name = self._context.button_names.get(self.cfg.button_positive) or self.cfg.button_positive
        negative_name = self._context.button_names.get(self.cfg.button_negative) or self.cfg.button_negative
        return f"{positive_name}/{negative_name}"


class JoystickPositionActionMapping(
    JoystickMappingMixin, PositionActionMapping["JoystickPositionActionMappingCfg", "JoystickMappingContext"]
):
    """Class for mapping three axes to a position action."""


class JoystickPoseMapping(
    JoystickMappingMixin, PoseActionMapping["JoystickPoseActionMappingCfg", "JoystickMappingContext"]
):
    """Class for mapping three axes to a pose action."""


class JoystickScaleModifierMapping(
    JoystickMappingMixin, ScaleModifierMapping["JoystickScaleModifierMappingCfg", "JoystickMappingContext"]
):
    """Configuration for mapping a button to a scale modifier."""

    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # Ensure button is not already in use.
        self._context.reserve_button(self.cfg.button)

        self._button_name = str(self._context.button_names.get(self.cfg.button) or self.cfg.button)

    @override
    def update(self) -> None:
        is_pressed = self._joystick.get_button(self.cfg.button)
        self._update(is_pressed)

    @property
    @override
    def _input_name(self) -> str:
        return self._button_name
