from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence, override

import numpy as np

from .buttons import BUTTON_NAMES

if TYPE_CHECKING:
    from .mapping_cfg import (
        JoystickMappingCfg,
        JoystickPositionMappingCfg,
        JoystickScalarAnalogMappingCfg,
        JoystickScalarButtonMappingCfg,
        JoystickScalarHatMappingCfg,
    )

# Only import pygame if Joystick is actually used for faster load time and to remove duplicate SDLApplication on macos
_pygame = None
def _load_pygame():
    global _pygame
    if _pygame is None:
        import pygame

        _pygame = pygame
    return _pygame


class JoystickMapping(ABC):
    def __init__(self, cfg: JoystickMappingCfg) -> None:
        self.cfg: JoystickMappingCfg = cfg

        pygame = _load_pygame()
        self._joystick = pygame.joystick.Joystick(0)

    @property
    @abstractmethod
    def value(self) -> Sequence[float]:
        raise NotImplementedError()

    @property
    @abstractmethod
    def info(self) -> str:
        raise NotImplementedError()


class JoystickScalarAnalogMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickScalarAnalogMappingCfg) -> None:
        super().__init__(cfg)

        self.cfg: JoystickScalarAnalogMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        # XXX: Identify trigger by resting position. Assumes trigger is not held on start.
        self.is_trigger = self._joystick.get_axis(self.cfg.axis_id) < -0.9

    @property
    @override
    def value(self) -> Sequence[float]:
        value_unscaled = self._joystick.get_axis(self.cfg.axis_id)

        if self.is_trigger:
            # Triggers range from -1 unpressed to 1 pressed. Remap to range [0, 1].
            value_unscaled = np.interp(value_unscaled, [-1.0, 1.0], [0.0, 1.0])
        else:
            # Thumbsticks don't always return to zero when released. Ignore too small deviations.
            if abs(value_unscaled) < self.cfg.thumbstick_deadzone:
                value_unscaled = 0.0

        direction = -1.0 if self.cfg.is_inverted else +1.0
        value_scaled = float(value_unscaled * direction * self.cfg.magnitude)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        return f"Stick/Trigger {self.cfg.axis_id}"


class JoystickScalarHatMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickScalarHatMappingCfg) -> None:
        super().__init__(cfg)

        self.cfg: JoystickScalarHatMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.hat_index = 0 if self.cfg.hat_axis == "x" else 1

    @property
    @override
    def value(self) -> Sequence[float]:
        hat = self._joystick.get_hat(0)
        value_unscaled = hat[self.hat_index]
        value_scaled = float(value_unscaled * self.cfg.magnitude)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        return f"D-Pad {self.cfg.hat_axis}"


class JoystickScalarButtonMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickScalarButtonMappingCfg) -> None:
        super().__init__(cfg)

        self.cfg: JoystickScalarButtonMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

    @property
    @override
    def value(self) -> Sequence[float]:
        is_positive_pressed = self._joystick.get_button(self.cfg.button_positive)
        is_negative_pressed = self._joystick.get_button(self.cfg.button_negative)
        # +1 if positive pressed, -1 if negative pressed, 0 if none/both
        value_unscaled = float(is_positive_pressed) - float(is_negative_pressed)
        value_scaled = float(value_unscaled * self.cfg.magnitude)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        positive_name = BUTTON_NAMES.get(self.cfg.button_positive) or self.cfg.button_positive
        negative_name = BUTTON_NAMES.get(self.cfg.button_negative) or self.cfg.button_negative
        return f"Buttons {positive_name}/{negative_name}"


class JoystickPositionMapping(JoystickMapping):

    @override
    def __init__(self, cfg: JoystickPositionMappingCfg) -> None:
        super().__init__(cfg)

        self.cfg: JoystickPositionMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.x = self.cfg.x.class_type(self.cfg.x)
        self.y = self.cfg.y.class_type(self.cfg.y)
        self.z = self.cfg.z.class_type(self.cfg.z)

    @property
    @override
    def value(self) -> Sequence[float]:
        return (*self.x.value, *self.y.value, *self.z.value)

    @property
    @override
    def info(self) -> str:
        return f"X: {self.x.info}, Y: {self.y.info}, Z: {self.z.info}"
