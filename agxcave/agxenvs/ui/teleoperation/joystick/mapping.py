from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, override

import numpy as np

from .buttons import BUTTON_NAMES

if TYPE_CHECKING:
    from pygame.joystick import JoystickType as PygameJoystick

    from .mapping_cfg import (
        JoystickMappingCfg,
        JoystickScalarAnalogMappingCfg,
        JoystickScalarButtonMappingCfg,
        JoystickScalarHatMappingCfg,
    )


class JoystickMapping(ABC):
    def __init__(self, cfg: JoystickMappingCfg, joystick: PygameJoystick) -> None:
        self.cfg = cfg
        self.joystick = joystick

    @property
    @abstractmethod
    def value(self) -> float:
        raise NotImplementedError()

    @property
    @abstractmethod
    def info(self) -> str:
        raise NotImplementedError()


class JoystickScalarAnalogMapping(JoystickMapping):
    cfg: JoystickScalarAnalogMappingCfg

    @override
    def __init__(self, cfg: JoystickScalarAnalogMappingCfg, joystick: PygameJoystick) -> None:
        super().__init__(cfg, joystick)

        # XXX: Identify trigger by resting position. Assumes trigger is not held on start.
        self.is_trigger = self.joystick.get_axis(self.cfg.axis_id) < -0.9

    @property
    @override
    def value(self) -> float:
        value_unscaled = self.joystick.get_axis(self.cfg.axis_id)

        if self.is_trigger:
            # Triggers range from -1 unpressed to 1 pressed. Remap to range [0, 1].
            value_unscaled = np.interp(value_unscaled, [-1.0, 1.0], [0.0, 1.0])
        else:
            # Thumbsticks don't always return to zero when released. Ignore too small deviations.
            if abs(value_unscaled) < self.cfg.thumbstick_deadzone:
                value_unscaled = 0.0

        direction = -1.0 if self.cfg.is_inverted else +1.0
        value_scaled = float(value_unscaled * direction * self.cfg.magnitude)
        return value_scaled

    @property
    @override
    def info(self) -> str:
        return f"Stick/Trigger {self.cfg.axis_id}"


class JoystickScalarHatMapping(JoystickMapping):
    cfg: JoystickScalarHatMappingCfg

    @override
    def __init__(self, cfg: JoystickScalarHatMappingCfg, joystick: PygameJoystick) -> None:
        super().__init__(cfg, joystick)

        self.hat_index = 0 if self.cfg.hat_axis == "x" else 1

    @property
    @override
    def value(self) -> float:
        hat = self.joystick.get_hat(0)
        value_unscaled = hat[self.hat_index]
        value_scaled = float(value_unscaled * self.cfg.magnitude)
        return value_scaled

    @property
    @override
    def info(self) -> str:
        return f"D-Pad {self.cfg.hat_axis}"


class JoystickScalarButtonMapping(JoystickMapping):
    cfg: JoystickScalarButtonMappingCfg

    @property
    @override
    def value(self) -> float:
        is_positive_pressed = self.joystick.get_button(self.cfg.button_positive)
        is_negative_pressed = self.joystick.get_button(self.cfg.button_negative)
        # +1 if positive pressed, -1 if negative pressed, 0 if none/both
        value_unscaled = float(is_positive_pressed) - float(is_negative_pressed)
        value_scaled = float(value_unscaled * self.cfg.magnitude)
        return value_scaled

    @property
    @override
    def info(self) -> str:
        positive_name = BUTTON_NAMES.get(self.cfg.button_positive) or self.cfg.button_positive
        negative_name = BUTTON_NAMES.get(self.cfg.button_negative) or self.cfg.button_negative
        return f"Buttons {positive_name}/{negative_name}"
