# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

from __future__ import annotations

from typing import Callable, Union, Sequence
import numpy as np

import agxRender
from agxPythonModules.utils.callbacks import KeyboardCallback as Input

from .teleop_base import TeleopDeviceBase      # template base
from .teleop_cfg import KeyboardControlCfg  # per-joint config


class KeyboardControl(TeleopDeviceBase):
    """Incremental joint control through keyboard bindings."""

    # ───────────────────────── template hooks ────────────────────────────
    def _initialize_impl(self) -> None:
        """
        Set up key bindings and internal buffers.
        Called automatically from TeleopDeviceBase.__init__().
        """
        # value buffers
        self._value   = {j: 0.0 for j in self.cfg.joint_mappings}
        self._pressed = {j: False for j in self.cfg.joint_mappings}
        self._callbacks: dict[str, Callable] = {}
        self._terminate_episode = False

        # build "key → (joint, direction)" lookup
        bindings: dict[Union[int, str], tuple[str, float]] = {}
        for joint, jm in self.cfg.joint_mappings.items():
            bindings[jm.key_positive] = (joint, +1.0)
            bindings[jm.key_negative] = (joint, -1.0)

        # register callbacks
        for raw_key, (joint, direction) in bindings.items():
            def _cb(evt, j=joint, d=direction):
                jm = self.cfg.joint_mappings[j]
                if evt.down:
                    if not self._pressed[j]:
                        new = self._value[j] + d * jm.increment
                        self._value[j] = float(
                            np.clip(new, jm.min_value, jm.max_value)
                        )
                        self._pressed[j] = True
                else:
                    self._pressed[j] = False

            Input.bind(
                name=f"kb_{joint}_{int(direction)}",
                key=raw_key,
                callback=_cb,
            )

        # global shortcuts
        Input.bind(name="close_app",  key="q", callback=self._on_close)
        Input.bind(
            name="toggle_human",
            key="a",
            callback=self._on_toggle,
            mode=Input.Mode.NATIVE,
        )
        Input.bind(name="terminate_episode", key="t", callback=self._on_terminate_episode)

    def _setup_bindings(self) -> None:
        """Optional on-screen helper text."""
        if self.app:
            self.sd = self.app.getSceneDecorator()
            self.sd.setFontSize(self.sd.getFontSize() / 2)
        else:
            self.sd = None

    # ───────────────────────── public API ────────────────────────────────
    def reset(self) -> None:
        """Clear joint commands and key-pressed state."""
        for j in self._value:
            self._value[j] = 0.0
            self._pressed[j] = False
        self._terminate_episode = False

    def get_action(self) -> np.ndarray:
        """Return current joint command vector (ordered as in cfg)."""
        return np.array([self._value[j] for j in self.cfg.joint_mappings],
                        dtype=np.float32)

    # human_enabled() and should_close() inherited from base ──────────────
    # we only need small helpers to update the internal flags
    # --------------------------------------------------------------------
    def _on_close(self, evt) -> None:
        if evt.down:
            self._should_close = True

    def _on_toggle(self, evt) -> None:
        if evt.down:
            self._human_on = not self._human_on
            self.reset()                      # avoid stale key states

    def _on_terminate_episode(self, evt) -> None:
        if evt.down:
            self._terminate_episode = True

    def should_terminate_episode(self) -> bool:
        """Check if episode termination was requested."""
        return self._terminate_episode

    # extra utility -------------------------------------------------------
    def add_callback(self, key: str, func: Callable) -> None:
        """Bind an extra callback to *key* (fires on key-down)."""
        def _cb(evt):
            if evt.down:
                func()
        self._callbacks[key] = func
        Input.bind(name=f"usercb_{key}", key=key, callback=_cb)

    def print_info(self) -> None:
        """Write current joint values to the AGX overlay (if any)."""
        if self.sd:
            self.sd.setText(0, str(self), agxRender.Color.Orange().asVec4f())

    def get_info(self) -> Sequence[str]:
        lines = ["KeyboardControl (joint)", "-" * 50]
        for j, jm in self.cfg.joint_mappings.items():
            lines.append(f"{j:<15s} | {jm.doc}")
        lines.append("-" * 50)
        lines.append(f"a: Toggle human on: {self._human_on}")
        lines.append("q: Close application")
        lines.append("t: Terminate episode")
        return lines


    # nice string representation -----------------------------------------
    def __str__(self) -> str:
        return "\n".join(self.get_info())
