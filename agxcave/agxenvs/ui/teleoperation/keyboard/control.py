from __future__ import annotations

from typing import TYPE_CHECKING, Callable, override

import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback

from ..control import TeleoperationControl
from .keys import CLOSE_KEY, TERMINATE_EPISODE_KEY, TOGGLE_HUMAN_KEY

if TYPE_CHECKING:
    from .control_cfg import KeyboardControlCfg


class KeyboardControl(TeleoperationControl):
    """Incremental scalar (e.g., joint) control through keyboard bindings."""

    cfg: KeyboardControlCfg

    # ───────────────────────── template hooks ────────────────────────────
    @override
    def _initialize_impl(self) -> None:
        """
        Set up key bindings and internal buffers.
        Called automatically from TeleopDeviceBase.__init__().
        """
        self._callbacks: dict[str, Callable] = {}
        self._terminate_episode = False
        self._terminate_pressed = False

        position_mappings = {name: mapping.class_type(mapping) for name, mapping in self.cfg.position_mappings.items()}
        scalar_mappings = {name: mapping.class_type(mapping) for name, mapping in self.cfg.scalar_mappings.items()}
        self._mappings = position_mappings | scalar_mappings
        # Register callbacks for each mapped key.
        for name, mapping in self._mappings.items():
            mapping.bind_keys(mapping_name=name)

        # global shortcuts
        KeyboardCallback.bind(name="close_app", key=CLOSE_KEY, callback=self._on_close)
        KeyboardCallback.bind(
            name="toggle_human",
            key=TOGGLE_HUMAN_KEY,
            callback=self._on_toggle_human,
            mode=KeyboardCallback.Mode.NATIVE,
        )
        KeyboardCallback.bind(name="terminate_episode", key=TERMINATE_EPISODE_KEY, callback=self._on_terminate_episode)

    # ───────────────────────── public API ────────────────────────────────
    @override
    def reset(self) -> None:
        self._terminate_episode = False

    @override
    def get_action(self) -> np.ndarray:
        """Return current command vector."""
        values: list[float] = []
        for mapping in self._mappings.values():
            values.extend(mapping.value)
        return np.asarray(values, dtype=np.float32)

    # human_enabled() and should_close() inherited from base ──────────────
    # we only need small helpers to update the internal flags
    # --------------------------------------------------------------------
    def _on_close(self, evt) -> None:
        if evt.down:
            self._should_close = True

    def _on_toggle_human(self, evt) -> None:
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
        KeyboardCallback.bind(name=f"usercb_{key}", key=key, callback=_cb)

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
