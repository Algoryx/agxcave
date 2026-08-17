from __future__ import annotations

from typing import Callable
import numpy as np

import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback as Input

from agxcave.agxenvs.ui.teleop_base import TeleopDeviceBase
from .teleop_cfg import KeyboardControlCfg


class KeyboardControl(TeleopDeviceBase):
    """Incremental scalar (e.g., joint) control through keyboard bindings."""

    # ───────────────────────── template hooks ────────────────────────────
    def _initialize_impl(self) -> None:
        """
        Set up key bindings and internal buffers.
        Called automatically from TeleopDeviceBase.__init__().
        """
        # value buffers
        self._value = dict.fromkeys(self.cfg.scalar_mappings, 0.0)
        self._pressed = dict.fromkeys(self.cfg.scalar_mappings, False)
        self._callbacks: dict[str, Callable] = {}
        self._terminate_episode = False
        self._terminate_pressed = False

        # build "key → (scalar, direction)" lookup
        bindings: dict[int | str, tuple[str, float]] = {}
        for name, mapping in self.cfg.scalar_mappings.items():
            match mapping:
                case KeyboardControlCfg.ScalarKeyMappingCfg():
                    bindings[mapping.key_positive] = (name, +1.0)
                    bindings[mapping.key_negative] = (name, -1.0)

                case _:
                    raise NotImplementedError(f"Keyboard mapping of type {type(mapping)} not implemented.")

        # register callbacks
        for raw_key, (name, direction) in bindings.items():

            def _cb(evt, name=name, direction=direction):
                mapping = self.cfg.scalar_mappings[name]
                if evt.down:
                    if not self._pressed[name]:
                        match mapping:
                            case KeyboardControlCfg.ScalarKeyMappingCfg():
                                value_unclipped = self._value[name] + direction * mapping.increment
                                value_clipped = float(np.clip(value_unclipped, mapping.min_value, mapping.max_value))
                                self._value[name] = value_clipped
                                self._pressed[name] = True

                            case _:
                                raise NotImplementedError(f"Keyboard mapping of type {type(mapping)} not implemented.")

                else:
                    self._pressed[name] = False

            Input.bind(
                name=f"kb_{name}_{int(direction)}",
                key=raw_key,
                callback=_cb,
            )

        # global shortcuts
        # TODO: Prevent user from mapping reserved keys.
        Input.bind(name="close_app", key="q", callback=self._on_close)
        Input.bind(
            name="toggle_human",
            key="a",
            callback=self._on_toggle,
            mode=Input.Mode.NATIVE,
        )
        Input.bind(name="terminate_episode", key="t", callback=self._on_terminate_episode)

    # ───────────────────────── public API ────────────────────────────────
    def reset(self) -> None:
        """Clear commands and key-pressed state."""
        for j in self._value:
            self._value[j] = 0.0
            self._pressed[j] = False
        self._terminate_episode = False

    def get_action(self) -> np.ndarray:
        """Return current command vector."""
        return np.fromiter(self._value.values(), dtype=np.float32)

    # human_enabled() and should_close() inherited from base ──────────────
    # we only need small helpers to update the internal flags
    # --------------------------------------------------------------------
    def _on_close(self, evt) -> None:
        if evt.down:
            self._should_close = True

    def _on_toggle(self, evt) -> None:
        if evt.down:
            self._human_on = not self._human_on
            self.reset()  # avoid stale key states

    def _on_terminate_episode(self, evt) -> None:
        if evt.down and not self._terminate_pressed:
            self._terminate_episode = True
        self._terminate_pressed = evt.down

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

    def get_info(self) -> list[str]:
        lines = ["KeyboardControl (joint)", "-" * 50]
        for j, jm in self.cfg.scalar_mappings.items():
            lines.append(f"{j:<15s} | {jm.doc}")
        lines.append("-" * 50)
        lines.append(f"a: Toggle human on: {self._human_on}")
        lines.append("q: Close application")
        lines.append("t: Terminate episode")
        return lines

    # nice string representation -----------------------------------------
    def __str__(self) -> str:
        return "\n".join(self.get_info())
