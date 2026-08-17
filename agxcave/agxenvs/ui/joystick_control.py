from __future__ import annotations
from typing import Sequence

import numpy as np

from .teleop_base import TeleopDeviceBase
from .teleop_cfg import JoystickControlCfg

_pygame = None


# Only import pygame if Joystick is actually used for faster load time and to remove duplicate SDLApplication on macos
def _load_pygame():
    global _pygame
    if _pygame is None:
        import pygame

        _pygame = pygame
    return _pygame


BUTTON_NAMES = {
    0: "A/Cross",
    1: "B/Circle",
    2: "Y/Triangle",
    3: "X/Square",
    4: "LB/L1",
    5: "RB/R1",
    6: "LT/L2",
    7: "RT/R2",
    8: "Back",
    9: "Start",
    11: "LS/L3",
    12: "RS/R3",
}

TERMINATE_EPISODE_BUTTON = 8
CLOSE_BUTTON = 9
RESERVED_BUTTONS = (CLOSE_BUTTON, TERMINATE_EPISODE_BUTTON)


class JoystickControl(TeleopDeviceBase):
    """Human control with a joystick using state-based polling."""

    def _initialize_impl(self) -> None:
        # Prevent mapping reserved buttons.
        for mapping in self.cfg.scalar_mappings.values():
            if isinstance(mapping, JoystickControlCfg.ScalarButtonMappingCfg):
                for button in RESERVED_BUTTONS:
                    if button in (mapping.button_positive, mapping.button_negative):
                        raise ValueError(f"Cannot map the reserved button {BUTTON_NAMES[button]} (button {button})")

        pygame = _load_pygame()
        pygame.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No joystick detected - please connect a controller.")
        self._joy = pygame.joystick.Joystick(0)
        self._human_on = True

        self._values = {name: 0.0 for name in self.cfg.scalar_mappings}

        # XXX: Identify triggers by resting position. Assumes triggers are not held on start.
        self._trigger_axis_ids = set()
        pygame.event.pump()
        for i in range(self._joy.get_numaxes()):
            if self._joy.get_axis(i) < -0.9:
                self._trigger_axis_ids.add(i)

    def reset(self) -> None:
        for name in self._values:
            self._values[name] = 0.0
        self._terminate_episode = False

    def get_action(self) -> np.ndarray:
        pygame = _load_pygame()
        for evt in pygame.event.get():
            if evt.type == pygame.QUIT:
                self._should_close = True
            elif evt.type == pygame.JOYBUTTONDOWN:
                if evt.button == CLOSE_BUTTON:
                    self._should_close = True
                elif evt.button == TERMINATE_EPISODE_BUTTON:
                    self._terminate_episode = True

        hat_x, hat_y = (0, 0)
        if self._joy.get_numhats():
            hat_x, hat_y = self._joy.get_hat(0)

        for name, mapping in self.cfg.scalar_mappings.items():
            match mapping:
                case JoystickControlCfg.ScalarAnalogMappingCfg():
                    # TODO: Replace hardcoded inversion with a config member.
                    value_unscaled = -self._joy.get_axis(mapping.axis_id)

                    if mapping.axis_id in self._trigger_axis_ids:
                        # Triggers range from -1 unpressed to 1 pressed. Remap to range [0, 1].
                        value_unscaled = np.interp(value_unscaled, [-1.0, 1.0], [0.0, 1.0])
                    else:
                        # Thumbsticks don't always return to zero when released. Ignore too small deviations.
                        if abs(value_unscaled) < mapping.thumbstick_deadzone:
                            value_unscaled = 0.0

                case JoystickControlCfg.ScalarHatMappingCfg():
                    value_unscaled = hat_x if mapping.hat_axis == "x" else hat_y

                case JoystickControlCfg.ScalarButtonMappingCfg():
                    is_positive_pressed = self._joy.get_button(mapping.button_positive)
                    is_negative_pressed = self._joy.get_button(mapping.button_negative)
                    # +1 if positive pressed, -1 if negative pressed, 0 if none/both
                    value_unscaled = float(is_positive_pressed) - float(is_negative_pressed)

                case _:
                    raise NotImplementedError(f"Joystick mapping of type {type(mapping)} not implemented.")

            value_scaled = float(value_unscaled * mapping.magnitude)
            self._values[name] = value_scaled

        return np.fromiter(self._values.values(), dtype=np.float32)

    def should_terminate_episode(self) -> bool:
        return self._terminate_episode

    def get_info(self) -> Sequence[str]:
        """Return help information for display."""
        lines = ["Joystick Control", "-" * 50]
        for name, mapping in self.cfg.scalar_mappings.items():
            match mapping:
                case JoystickControlCfg.ScalarAnalogMappingCfg():
                    lines.append(f"{name:<15s} | Stick/Trigger {mapping.axis_id}")

                case JoystickControlCfg.ScalarHatMappingCfg():
                    lines.append(f"{name:<15s} | D-Pad {mapping.hat_axis}")

                case JoystickControlCfg.ScalarButtonMappingCfg():
                    positive_name = BUTTON_NAMES.get(mapping.button_positive) or mapping.button_positive
                    negative_name = BUTTON_NAMES.get(mapping.button_negative) or mapping.button_negative
                    lines.append(f"{name:<15s} | Buttons {positive_name}/{negative_name}")

                case _:
                    raise NotImplementedError(f"Joystick mapping of type {type(mapping)} not implemented.")

        lines.append("-" * 50)
        lines.append(f"{BUTTON_NAMES[TERMINATE_EPISODE_BUTTON]} (button {TERMINATE_EPISODE_BUTTON}): Terminate episode")
        lines.append(f"{BUTTON_NAMES[CLOSE_BUTTON]} (button {CLOSE_BUTTON}): Close application")
        return lines

    def __str__(self) -> str:
        return "\n".join(self.get_info())
