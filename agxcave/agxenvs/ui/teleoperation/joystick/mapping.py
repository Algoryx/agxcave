from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, override

import numpy as np

from ..mapping import TeleoperationMapping
from .buttons import get_button_names

if TYPE_CHECKING:
    from ..mapping_cfg import TeleoperationMappingCfg
    from .mapping_cfg import (
        JoystickPoseMappingCfg,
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


class JoystickMapping(TeleoperationMapping):
    """Base class for joystick/gamepad mapping."""

    def __init__(self, cfg: TeleoperationMappingCfg) -> None:
        super().__init__(cfg)

        pygame = _load_pygame()
        self._joystick = pygame.joystick.Joystick(0)


class JoystickScalarAnalogMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickScalarAnalogMappingCfg) -> None:
        super().__init__(cfg)

        self.cfg: JoystickScalarAnalogMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        # XXX: Identify trigger by resting position. Assumes trigger is not held on start.
        self.is_trigger = self._joystick.get_axis(self.cfg.axis_id) < -0.9

    @property
    @override
    def values(self) -> Sequence[float]:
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
        return f"Analog {self.cfg.axis_id}"


class JoystickScalarHatMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickScalarHatMappingCfg) -> None:
        super().__init__(cfg)

        self.cfg: JoystickScalarHatMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.hat_index = 0 if self.cfg.hat_axis == "x" else 1

    @property
    @override
    def values(self) -> Sequence[float]:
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

        self.is_positive_active = False
        self.is_negative_active = False

    @property
    @override
    def values(self) -> Sequence[float]:
        was_positive_pressed = self.is_positive_active
        was_negative_pressed = self.is_negative_active
        is_positive_pressed = self._joystick.get_button(self.cfg.button_positive)
        is_negative_pressed = self._joystick.get_button(self.cfg.button_negative)
        if self.cfg.is_latching:
            self.is_positive_active = (is_positive_pressed or was_positive_pressed) and not is_negative_pressed
            self.is_negative_active = (is_negative_pressed or was_negative_pressed) and not is_positive_pressed
        else:
            self.is_positive_active = is_positive_pressed
            self.is_negative_active = is_negative_pressed

        # +1 if positive pressed, -1 if negative pressed, 0 if none/both
        value_unscaled = float(self.is_positive_active) - float(self.is_negative_active)
        value_scaled = float(value_unscaled * self.cfg.magnitude)
        return (value_scaled,)

    @property
    @override
    def info(self) -> str:
        button_names = get_button_names()
        positive_name = button_names.get(self.cfg.button_positive) or self.cfg.button_positive
        negative_name = button_names.get(self.cfg.button_negative) or self.cfg.button_negative
        return f"{positive_name}/{negative_name}"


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
    def values(self) -> Sequence[float]:
        return (*self.x.values, *self.y.values, *self.z.values)

    @property
    @override
    def info(self) -> str:
        return f"x: {self.x.info}, y: {self.y.info}, z: {self.z.info}"


class JoystickPoseMapping(JoystickMapping):
    @override
    def __init__(self, cfg: JoystickPoseMappingCfg) -> None:
        super().__init__(cfg)

        self.cfg: JoystickPoseMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.pos_x = self.cfg.pos_x.class_type(self.cfg.pos_x)
        self.pos_y = self.cfg.pos_y.class_type(self.cfg.pos_y)
        self.pos_z = self.cfg.pos_z.class_type(self.cfg.pos_z)

        self.rot_x = self.cfg.rot_x.class_type(self.cfg.rot_x)
        self.rot_y = self.cfg.rot_y.class_type(self.cfg.rot_y)
        self.rot_z = self.cfg.rot_z.class_type(self.cfg.rot_z)

    @property
    @override
    def values(self) -> Sequence[float]:
        return (
            *self.pos_x.values,
            *self.pos_y.values,
            *self.pos_z.values,
            *self.rot_x.values,
            *self.rot_y.values,
            *self.rot_z.values,
        )

    @property
    @override
    def info(self) -> str:
        return (
            f"pos_x: {self.pos_x.info}, pos_y: {self.pos_y.info}, pos_z: {self.pos_z.info}, "
            f"rot_x: {self.rot_x.info}, rot_y: {self.rot_y.info}, rot_z: {self.rot_z.info}"
        )
