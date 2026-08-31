from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, Sequence, override

import numpy as np

from ..mapping import Mapping, PoseMapping, PositionMapping, ScalarMapping, ScaleModifierMapping
from .buttons import RESERVED_BUTTONS, get_button_names

if TYPE_CHECKING:
    from .mapping_cfg import (
        JoystickScalarAnalogMappingCfg,
        JoystickScalarButtonMappingCfg,
        JoystickScalarHatMappingCfg,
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
    """

    _mapped_axes: ClassVar[set[int]] = set()
    _mapped_hats: ClassVar[set[Literal["x", "y"]]] = set()
    _mapped_buttons: ClassVar[set[int]] = set()

    @classmethod
    def reserve_axis(cls, axis_id: int) -> None:
        """Raises error if axis is already in use, either reserved or mapped."""

        if axis_id in cls._mapped_axes:
            raise ValueError(f"Cannot map axis '{axis_id}': axis is already mapped.")

        cls._mapped_axes.add(axis_id)

    @classmethod
    def reserve_hat(cls, hat_axis: Literal["x", "y"]) -> None:
        """Raises error if hat is already in use, either reserved or mapped."""

        if hat_axis in cls._mapped_hats:
            raise ValueError(f"Cannot map hat '{hat_axis}': hat is already mapped.")

        cls._mapped_hats.add(hat_axis)

    @classmethod
    def reserve_button(cls, button: int) -> None:
        """Raises error if button is already in use, either reserved or mapped."""

        button_names = get_button_names()

        if button in RESERVED_BUTTONS:
            raise ValueError(f"Cannot map button '{button_names[button]}': button is reserved.")
        elif button in cls._mapped_buttons:
            raise ValueError(f"Cannot map button '{button_names[button]}': button is already mapped.")

        cls._mapped_buttons.add(button)

    @classmethod
    def reset_reserved(cls):
        """Resets the stored mapped axes, hats and buttons."""

        cls._mapped_axes = set()
        cls._mapped_hats = set()
        cls._mapped_buttons = set()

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


class JoystickScalarAnalogMapping(JoystickMappingMixin, ScalarMapping):
    """Class for mapping a thumbstick axis or trigger to a scalar."""

    cfg: JoystickScalarAnalogMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self.reserve_axis(self.cfg.axis_id)

        # XXX: Identify trigger by resting position. Assumes trigger is not held on start.
        self._is_trigger = self._joystick.get_axis(self.cfg.axis_id) < -0.9

    @override
    def reset(self) -> None:
        return

    @property
    @override
    def values(self) -> Sequence[float]:
        value_unscaled = self._joystick.get_axis(self.cfg.axis_id)

        if self._is_trigger:
            # Triggers range from -1 unpressed to 1 pressed. Remap to range [0, 1].
            value_unscaled = np.interp(value_unscaled, [-1.0, 1.0], [0.0, 1.0])
        else:
            # Thumbsticks don't always return to zero when released. Ignore too small deviations.
            if abs(value_unscaled) < self.cfg.thumbstick_deadzone:
                value_unscaled = 0.0

        direction = -1.0 if self.cfg.is_inverted else +1.0
        value_scaled = float(value_unscaled * direction * self.cfg.magnitude * Mapping.scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        return f"Analog {self.cfg.axis_id}"


class JoystickScalarHatMapping(JoystickMappingMixin, ScalarMapping):
    """Class for mapping a D-pad axis to a scalar."""

    cfg: JoystickScalarHatMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self.reserve_hat(self.cfg.hat_axis)

        self._hat_index = 0 if self.cfg.hat_axis == "x" else 1

    @override
    def reset(self) -> None:
        return

    @property
    @override
    def values(self) -> Sequence[float]:
        hat = self._joystick.get_hat(0)
        value_unscaled = hat[self._hat_index]
        value_scaled = float(value_unscaled * self.cfg.magnitude * Mapping.scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        return f"D-Pad {self.cfg.hat_axis}"


class JoystickScalarButtonMapping(JoystickMappingMixin, ScalarMapping):
    """Class for mapping a pair of buttons to a scalar."""

    cfg: JoystickScalarButtonMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self.reserve_button(self.cfg.button_increase)
        self.reserve_button(self.cfg.button_decrease)

    @override
    def reset(self) -> None:
        self._is_increase_active = False
        self._is_decrease_active = False

    @property
    @override
    def values(self) -> Sequence[float]:
        was_increase_pressed = self._is_increase_active
        was_decrease_pressed = self._is_decrease_active
        is_increase_pressed = self._joystick.get_button(self.cfg.button_increase)
        is_decrease_pressed = self._joystick.get_button(self.cfg.button_decrease)

        if self.cfg.is_latching:
            is_increase_latched = is_increase_pressed or was_increase_pressed
            is_decrease_latched = is_decrease_pressed or was_decrease_pressed
            self._is_increase_active = is_increase_latched and not is_decrease_pressed
            self._is_decrease_active = is_decrease_latched and not is_increase_pressed
        else:
            self._is_increase_active = is_increase_pressed
            self._is_decrease_active = is_decrease_pressed

        # +1 if increase pressed, -1 if decrease pressed, 0 if none/both
        value_unscaled = float(self._is_increase_active) - float(self._is_decrease_active)
        value_scaled = float(value_unscaled * self.cfg.magnitude * Mapping.scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        button_names = get_button_names()
        increase_name = button_names.get(self.cfg.button_increase) or self.cfg.button_increase
        decrease_name = button_names.get(self.cfg.button_decrease) or self.cfg.button_decrease
        return f"{increase_name}/{decrease_name}"


class JoystickPositionMapping(JoystickMappingMixin, PositionMapping):
    """Class for mapping three axes to a position."""


class JoystickPoseMapping(JoystickMappingMixin, PoseMapping):
    """Class for mapping three axes to a pose."""


class JoystickScaleModifierMapping(JoystickMappingMixin, ScaleModifierMapping):
    """Configuration for mapping a button to a scale modifier."""

    cfg: JoystickScaleModifierMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self.reserve_button(self.cfg.button)

        self._button_name = str(get_button_names().get(self.cfg.button) or self.cfg.button)

    @override
    def reset(self) -> None:
        super().reset()

        self._was_pressed = False

    @property
    @override
    def values(self) -> Sequence[float]:
        self._update()

        return super().values

    @property
    @override
    def _input_name(self) -> str:
        return self._button_name

    def _update(self) -> None:
        """Updates the state of the modifier."""

        is_pressed = self._joystick.get_button(self.cfg.button)

        match self.cfg.mode:
            case "hold":
                self._is_active = is_pressed

            case "toggle":
                if is_pressed and not self._was_pressed:
                    self._is_active = not self._is_active

            case _:
                raise ValueError(f"Invalid mode: {self.cfg.mode}")

        self._was_pressed = is_pressed
