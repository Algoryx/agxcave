# file: agxcave/agxenvs/ui/joystick_control.py

from __future__ import annotations
import pygame
import numpy as np

import agxRender

from .teleop_base import TeleopDeviceBase
from .teleop_cfg import JoystickControlCfg


class JoystickControl(TeleopDeviceBase):
    """
    Human control with a joystick using a single, unified configuration.
    This version uses STATE-BASED POLLING for all inputs, ensuring real-time
    updates for both analog sticks and the D-Pad.
    """
    def _initialize_impl(self) -> None:
        pygame.init()
        if pygame.joystick.get_count() == 0:
            raise RuntimeError("No joystick detected – please connect a controller.")
        self._joy = pygame.joystick.Joystick(0)
        self._joy.init()
        print(f"[INFO] Using joystick: {self._joy.get_name()}")
        self._human_on = True

        self._value = {j: 0.0 for j in self.cfg.joint_mappings}
        
        # Auto-calibration for trigger axes
        self._trigger_axes = []
        pygame.event.pump()
        for i in range(self._joy.get_numaxes()):
            if self._joy.get_axis(i) < -0.9:
                self._trigger_axes.append(i)
        print(f"[INFO] Detected trigger axes: {self._trigger_axes}")

    def _setup_bindings(self) -> None:
        """Optional on-screen helper text."""
        if self.app:
            self.sd = self.app.getSceneDecorator()
            self.sd.setFontSize(self.sd.getFontSize() / 2)
        else:
            self.sd = None

    def reset(self) -> None:
        for j in self._value: self._value[j] = 0.0

    def get_action(self) -> np.ndarray:
        pygame.event.pump()
        for evt in pygame.event.get():
            if evt.type == pygame.QUIT:
                self._should_close = True
            elif evt.type == pygame.JOYBUTTONDOWN and evt.button == 7:
                self._should_close = True

        # ───────────────────────────────── 2. Snapshot controller state ───────────────────────
        hat_x, hat_y = (0, 0)
        if self._joy.get_numhats():
            hat_x, hat_y = self._joy.get_hat(0)          # one D-Pad per pad in practice

        # ───────────────────────────────── 3. Map inputs → joint values ───────────────────────
        for joint, jm in self.cfg.joint_mappings.items():

            # -------- Analog stick / trigger --------------------------------------------------
            if jm.axis_id is not None:
                raw = -self._joy.get_axis(jm.axis_id)     # invert sign (stick-up is +)

                # Treat trigger axes as one-sided [0 … 1]
                if jm.axis_id in self._trigger_axes:
                    raw = 0.5 * (raw + 1.0)               # map –1…1 → 0…1

                # Dead-zone
                if abs(raw) < jm.deadzone:
                    raw = 0.0

                # Scale and clamp
                scaled = np.clip(raw * jm.max_value, jm.min_value, jm.max_value)
                self._value[joint] = float(scaled)

            # -------- D-Pad (continuous) ------------------------------------------------------
            elif jm.hat_axis is not None:
                direction = hat_x if jm.hat_axis == 'x' else hat_y
                self._value[joint] = float(direction * jm.max_value)

        # ───────────────────────────────── 4. Assemble action vector ──────────────────────────
        return np.asarray(
            [self._value[name] for name in self.cfg.joint_mappings],
            dtype=np.float32,
        )

    def print_info(self) -> None:
        if self.app is None: return
        sd = self.app.getSceneDecorator()
        # This will now correctly display the real-time values.
        sd.setText(0, str(self), agxRender.Color_Black().asVec4f())

    def __str__(self) -> str:
        lines = ["Joystick Control (State-Based)"]
        lines.append("-------------------------------------")
        for joint, jm in self.cfg.joint_mappings.items():
            lines.append(f"{joint:<12s}: {self._value[joint]:>6.2f}")
        lines.append("-------------------------------------")
        lines.append("R2 button (button 7): Close application")
        return "\n".join(lines)