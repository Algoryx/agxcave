from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, override

import numpy as np

from agxcave.agxenvs.managers.action_manager import ActionTerm
from ..mapping import Mapping, PoseMapping, PositionMapping, ScalarMapping, ScaleModifierMapping
from .buttons import get_button_names

if TYPE_CHECKING:
    from .mapping_cfg import (
        JoystickScalarAnalogMappingCfg,
        JoystickScalarButtonMappingCfg,
        JoystickScalarHatMappingCfg,
        JoystickScaleModifierButtonMappingCfg,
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
    def __init__(self, cfg: JoystickScalarAnalogMappingCfg, action: ActionTerm) -> None:
        super().__init__(cfg, action)

        self.cfg: JoystickScalarAnalogMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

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
    def __init__(self, cfg: JoystickScalarHatMappingCfg, action: ActionTerm) -> None:
        super().__init__(cfg, action)

        self.cfg: JoystickScalarHatMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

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
    def __init__(self, cfg: JoystickScalarButtonMappingCfg, action: ActionTerm) -> None:
        super().__init__(cfg, action)

        self.cfg: JoystickScalarButtonMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.reset()

    @override
    def reset(self) -> None:
        self._is_positive_active = False
        self._is_negative_active = False

    @property
    @override
    def values(self) -> Sequence[float]:
        was_positive_pressed = self._is_positive_active
        was_negative_pressed = self._is_negative_active
        is_positive_pressed = self._joystick.get_button(self.cfg.button_positive)
        is_negative_pressed = self._joystick.get_button(self.cfg.button_negative)

        if self.cfg.is_latching:
            is_positive_latched = is_positive_pressed or was_positive_pressed
            is_negative_latched = is_negative_pressed or was_negative_pressed
            self._is_positive_active = is_positive_latched and not is_negative_pressed
            self._is_negative_active = is_negative_latched and not is_positive_pressed
        else:
            self._is_positive_active = is_positive_pressed
            self._is_negative_active = is_negative_pressed

        # +1 if positive pressed, -1 if negative pressed, 0 if none/both
        value_unscaled = float(self._is_positive_active) - float(self._is_negative_active)
        value_scaled = float(value_unscaled * self.cfg.magnitude * Mapping.scaling)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        button_names = get_button_names()
        positive_name = button_names.get(self.cfg.button_positive) or self.cfg.button_positive
        negative_name = button_names.get(self.cfg.button_negative) or self.cfg.button_negative
        return f"{positive_name}/{negative_name}"


class JoystickPositionMapping(JoystickMappingMixin, PositionMapping): ...


class JoystickPoseMapping(JoystickMappingMixin, PoseMapping): ...


class JoystickScaleModifierButtonMapping(JoystickMappingMixin, ScaleModifierMapping):
    def __init__(self, cfg: JoystickScaleModifierButtonMappingCfg, action: None = None) -> None:
        super().__init__(cfg, action)

        self.cfg: JoystickScaleModifierButtonMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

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
