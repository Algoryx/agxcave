# Karam Daaboul | daaboul@fzi.de

from __future__ import annotations

import time
from functools import partial
from typing import Callable
import numpy as np

import agxOSG
from agxPythonModules.utils.callbacks import KeyboardCallback as Input

from .keyboard_control_cfg import KeyboardControlCfg


class KeyboardControl:
    """Keyboard tele-operation for *joint* commands.

    Key features
    ------------
    * A joint command is **active** only when its key has been held for
      ``cfg.hold_time`` seconds.
    * `get_action()` always returns an array (zeros ⇒ no override).
    * Extra callbacks can be bound to arbitrary keys.
    * Ctrl+X to close the application.
    """

    # ------------------------------------------------------------------ init
    def __init__(
        self, cfg: KeyboardControlCfg, app: agxOSG.ExampleApplication | None = None
    ):
        self.cfg = cfg
        self._last_update: float = 0.0
        # runtime state
        # Whether the key is currently pressed for each joint.
        self._pressed: dict[str, bool] = {j: False for j in cfg.joint_mappings}
        # Time of last press for each joint.
        self._press_ts: dict[str, float] = {j: 0.0 for j in cfg.joint_mappings}
        # Direction (+1 or -1) indicating positive or negative movement.
        self._sign: dict[str, float] = {j: 0.0 for j in cfg.joint_mappings}
        self._should_close: bool = False
        # user callbacks (e.g. "R" to reset env)
        self._callbacks: dict[str, Callable] = {}

        # bind keys
        for joint, jm in cfg.joint_mappings.items():
            Input.bind(
                name=f"{joint}_pos",
                key=jm.key_positive,
                callback=partial(self._on_key, joint=joint, direction=+1.0),
            )
            Input.bind(
                name=f"{joint}_neg",
                key=jm.key_negative,
                callback=partial(self._on_key, joint=joint, direction=-1.0),
            )

        # Add Ctrl+X to close
        Input.bind(name="close_app", key="q", callback=self._on_close)

        if app:
            sd = app.getSceneDecorator()
            app.getSceneDecorator().setFontSize(sd.getFontSize() / 2)
            Input.printBindings(scene_decorator=sd)

    # fancy str (optional)
    def __str__(self):
        msg = "KeyboardControl (joint)\n"
        msg += "----------------------------------------------\n"
        for j, jm in self.cfg.joint_mappings.items():
            msg += f"{j:<15s}: +[{jm.key_positive}]  -[{jm.key_negative}]  | {jm.doc}\n"
        msg += "----------------------------------------------\n"
        msg += "q: Close application\n"
        return msg

    # --------------------------------------------------------- public API --
    def add_callback(self, key: str, func: Callable):
        """Bind an extra callback to *key* (see carb key names)."""
        self._callbacks[key] = func

    def reset(self):
        """Reset the keyboard control state."""
        for j in self._pressed:
            self._pressed[j] = False
            self._press_ts[j] = 0.0
            self._sign[j] = 0.0

    def get_action(self) -> np.ndarray:
        """Return joint command array (zeros if nothing active)."""
        now = time.perf_counter()
        cmd: list[float] = []

        for j, jm in self.cfg.joint_mappings.items():
            active = self._pressed[j] and (
                now - self._press_ts[j] >= self.cfg.hold_time
            )
            val = (self._sign[j] * jm.max_value) if active else 0.0
            cmd.append(val)

        return np.asarray(cmd, dtype=np.float32)

    def should_close(self) -> bool:
        """Check if the application should be closed."""
        return self._should_close

    # ---------------------------------------------------- internal helpers --
    def _on_key(self, data: Input.Data, *, joint: str, direction: float):
        """Callback for key press/release events."""
        if data.down:
            if not self._pressed[joint]:
                self._press_ts[joint] = time.perf_counter()
                self._pressed[joint] = True
                self._sign[joint] = direction
        else:  # key released
            self._pressed[joint] = False
            self._press_ts[joint] = 0.0
            self._sign[joint] = 0.0

        # user callbacks on key press
        if data.down and (kcb := self._callbacks.get(data.key)):
            kcb()

    # ---------------------------------------------------- internal helpers --
    def _on_close(self, data: Input.Data):
        """Callback for Ctrl+c to close the application."""
        if data.down:
            self._should_close = True
