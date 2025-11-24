# Karam Daaboul | daaboul@fzi.de

from __future__ import annotations

import pygame
import numpy as np

from .teleop_base import TeleopDeviceBase


class JoystickControl(TeleopDeviceBase):
    """Human control with a joystick using state-based polling."""

    def _initialize_impl(self) -> None:
        pygame.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError(
                "No joystick detected - please connect a controller."
            )
        self._joy = pygame.joystick.Joystick(0)
        self._joy.init()
        self._human_on = True

        self._value = {j: 0.0 for j in self.cfg.joint_mappings}

        self._trigger_axes = []
        pygame.event.pump()
        for i in range(self._joy.get_numaxes()):
            if self._joy.get_axis(i) < -0.9:
                self._trigger_axes.append(i)

    def reset(self) -> None:
        for j in self._value:
            self._value[j] = 0.0
        self._terminate_episode = False

    def get_action(self) -> np.ndarray:
        for evt in pygame.event.get():
            if evt.type == pygame.QUIT:
                self._should_close = True
            elif evt.type == pygame.JOYBUTTONDOWN and evt.button == 7:
                self._should_close = True
            elif evt.type == pygame.JOYBUTTONDOWN and evt.button == 6:
                self._terminate_episode = True

        hat_x, hat_y = (0, 0)
        if self._joy.get_numhats():
            hat_x, hat_y = self._joy.get_hat(0)

        for joint, jm in self.cfg.joint_mappings.items():
            if jm.axis_id is not None:
                raw = -self._joy.get_axis(jm.axis_id)

                if jm.axis_id in self._trigger_axes:
                    raw = 0.5 * (raw + 1.0)

                if abs(raw) < jm.deadzone:
                    raw = 0.0

                scaled = np.clip(
                    raw * jm.max_value, jm.min_value, jm.max_value
                )
                self._value[joint] = float(scaled)

            elif jm.hat_axis is not None:
                direction = hat_x if jm.hat_axis == 'x' else hat_y
                self._value[joint] = float(direction * jm.max_value)

            # 3) Button mapping ---------------------------------------------------
            elif jm.button_positive is not None or jm.button_negative is not None:
                pos_pressed = (
                    jm.button_positive is not None
                    and self._joy.get_button(jm.button_positive)
                )
                neg_pressed = (
                    jm.button_negative is not None
                    and self._joy.get_button(jm.button_negative)
                )
                # +1 if positive pressed, -1 if negative pressed, 0 if none/both
                raw = float(pos_pressed) - float(neg_pressed)
                scaled = np.clip(raw * jm.max_value, jm.min_value, jm.max_value)
                self._value[joint] = float(scaled)

        return np.asarray(
            [self._value[name] for name in self.cfg.joint_mappings],
            dtype=np.float32,
        )

    def should_terminate_episode(self) -> bool:
        return self._terminate_episode

    def get_info(self):
        """Return help information for display."""
        lines = ["Joystick Control", "-" * 50]
        for joint, jm in self.cfg.joint_mappings.items():
            if jm.axis_id is not None:
                lines.append(f"{joint:<15s} | Axis {jm.axis_id}")
            elif jm.hat_axis is not None:
                lines.append(f"{joint:<15s} | D-Pad {jm.hat_axis}")
            elif jm.button_positive is not None or jm.button_negative is not None:
                lines.append(
                    f"{joint:<15s} | Buttons +{jm.button_positive}, -{jm.button_negative}"
                )
        lines.append("-" * 50)
        lines.append("L2 button (button 6): Terminate episode")
        lines.append("R2 button (button 7): Close application")
        return lines

    def __str__(self) -> str:
        return "\n".join(self.get_info())
