from __future__ import annotations
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, override


import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback

from .joystick_buttons import BUTTON_NAMES, RESERVED_BUTTONS

if TYPE_CHECKING:
    import pygame

    from .teleop_cfg import JoystickControlCfg, JoystickMappingCfg, KeyboardControlCfg, KeyboardMappingCfg


class KeyboardMapping(ABC):
    def __init__(self, cfg: KeyboardMappingCfg) -> None:
        self.cfg = cfg

    @abstractmethod
    def bind_keys(self, mapping_name: str) -> None:
        raise NotImplementedError()

    @property
    @abstractmethod
    def value(self) -> float:
        raise NotImplementedError()

    @property
    @abstractmethod
    def info(self) -> str:
        raise NotImplementedError()

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError()


class KeyboardScalarKeyMapping(KeyboardMapping):
    cfg: KeyboardControlCfg.ScalarKeyMappingCfg

    @override
    def __init__(self, cfg: KeyboardControlCfg.ScalarKeyMappingCfg) -> None:
        super().__init__(cfg)

        self.reset()

    @override
    def bind_keys(self, mapping_name: str) -> None:
        def increase_callback(event: KeyboardCallback.Data):
            self._update(event, should_increase=True)

        def decrease_callback(event: KeyboardCallback.Data):
            self._update(event, should_increase=False)

        KeyboardCallback.bind(
            name=f"keyboard_{mapping_name}_increase",
            key=self.cfg.key_increase,
            callback=increase_callback,
        )
        KeyboardCallback.bind(
            name=f"keyboard_{mapping_name}_decrease",
            key=self.cfg.key_decrease,
            callback=decrease_callback,
        )

    @property
    @override
    def value(self) -> float:
        return self._value

    @property
    @override
    def info(self) -> str:
        raise NotImplementedError()

    @override
    def reset(self) -> None:
        self._value = 0.0
        self._is_pressed = False

    def _update(self, event: KeyboardCallback.Data, should_increase: bool) -> None:
        if event.down:
            if not self._is_pressed:
                direction = +1.0 if should_increase else -1.0
                value_unclipped = self._value + direction * self.cfg.increment
                value_clipped = float(np.clip(value_unclipped, self.cfg.min_value, self.cfg.max_value))
                self._value = value_clipped
                self._is_pressed = True
        else:
            self._is_pressed = False


class JoystickMapping(ABC):
    def __init__(self, cfg: JoystickMappingCfg, joystick: pygame.joystick.JoystickType) -> None:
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
    cfg: JoystickControlCfg.ScalarAnalogMappingCfg

    @override
    def __init__(self, cfg: JoystickControlCfg.ScalarAnalogMappingCfg, joystick: pygame.joystick.JoystickType) -> None:
        super().__init__(cfg, joystick)

        # XXX: Identify trigger by resting position. Assumes trigger is not held on start.
        self.is_trigger = self.joystick.get_axis(self.cfg.axis_id) < -0.9

    @property
    @override
    def value(self) -> float:
        # TODO: Replace hardcoded inversion with a config member.
        value_unscaled = -self.joystick.get_axis(self.cfg.axis_id)

        if self.is_trigger:
            # Triggers range from -1 unpressed to 1 pressed. Remap to range [0, 1].
            value_unscaled = np.interp(value_unscaled, [-1.0, 1.0], [0.0, 1.0])
        else:
            # Thumbsticks don't always return to zero when released. Ignore too small deviations.
            if abs(value_unscaled) < self.cfg.thumbstick_deadzone:
                value_unscaled = 0.0

        value_scaled = float(value_unscaled * self.cfg.magnitude)
        return value_scaled

    @property
    @override
    def info(self) -> str:
        return f"Stick/Trigger {self.cfg.axis_id}"


class JoystickScalarHatMapping(JoystickMapping):
    cfg: JoystickControlCfg.ScalarHatMappingCfg

    @override
    def __init__(self, cfg: JoystickControlCfg.ScalarHatMappingCfg, joystick: pygame.joystick.JoystickType) -> None:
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
    cfg: JoystickControlCfg.ScalarButtonMappingCfg

    @override
    def __init__(self, cfg: JoystickControlCfg.ScalarButtonMappingCfg, joystick: pygame.joystick.JoystickType) -> None:
        super().__init__(cfg, joystick)

        # Prevent mapping reserved buttons.
        for button in RESERVED_BUTTONS:
            if button in (self.cfg.button_positive, self.cfg.button_negative):
                raise ValueError(f"Cannot map the reserved button {BUTTON_NAMES[button]} (button {button})")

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
