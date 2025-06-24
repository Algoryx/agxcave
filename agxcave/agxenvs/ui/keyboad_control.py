# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com


from __future__ import annotations

from typing import Callable, Dict, Union
import numpy as np
import agxOSG

from agxPythonModules.utils.callbacks import KeyboardCallback as Input
from .keyboard_control_cfg import KeyboardControlCfg


class KeyboardControl:
    """Keyboard tele-operation for joint commands, incremental per key-press."""

    def __init__(
        self,
        cfg: KeyboardControlCfg,
        app: agxOSG.ExampleApplication | None = None,
    ):
        self.cfg = cfg
        self._value = {j: 0.0 for j in cfg.joint_mappings}
        self._pressed = {j: False for j in cfg.joint_mappings}

        self._callbacks: Dict[str, Callable] = {}
        self._should_close = False
        self._human_on = False

        # build key to (joint, direction) map
        bindings: Dict[Union[int, str], tuple[str, float]] = {}
        for joint, jm in cfg.joint_mappings.items():
            bindings[jm.key_positive] = (joint, +1.0)
            bindings[jm.key_negative] = (joint, -1.0)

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

        # q to quit
        Input.bind(
            name="close_app",
            key="q",
            callback=self._on_close,
        )

        # toggle human on/off
        Input.bind(
            name="toggle_human",
            key="a",
            callback=self._on_toggle,
            mode=Input.Mode.NATIVE
        )

        # Print bindings on screen
        self.sd = None
        if app:
            self.sd = app.getSceneDecorator()
            self.sd.setFontSize(self.sd.getFontSize() / 2)
            # Input.printBindings(scene_decorator=self.sd)

    def reset(self) -> None:
        for j in self._value:
            self._value[j] = 0.0
            self._pressed[j] = False

    def add_callback(self, key: str, func: Callable) -> None:
        """Bind an extra callback to *key*, firing on key-down."""
        def _cb(evt):
            if evt.down:
                func()

        self._callbacks[key] = func
        Input.bind(
            name=f"usercb_{key}",
            key=key,
            callback=_cb,
        )

    def print_info(self):
        if self.sd:
            self.sd.setText(0, str(self))

    def get_action(self) -> np.ndarray:
        action = np.array([self._value[j] for j in self.cfg.joint_mappings])
        return action

    def should_close(self) -> bool:
        return self._should_close

    def _on_close(self, evt) -> None:
        if evt.down:
            self._should_close = True

    def _on_toggle(self, evt) -> None:
        if not evt.down:
            return

        self._human_on = not self._human_on
        # clear any leftover presses/values so next press really is “fresh”
        self.reset()

    def human_enabled(self) -> bool:
        """Expose whether human teleop is currently enabled."""
        return self._human_on

    def __str__(self) -> str:
        lines = ["KeyboardControl (joint)", "-" * 50]
        for j, jm in self.cfg.joint_mappings.items():
            lines.append(
                f"{j:<15s} {self._value[j]:.2f} | {jm.doc}"
            )
        lines.append("-" * 50)
        lines.append(f"a: Toggle human on: {self._human_on}")
        lines.append("q: Close application")
        return "\n".join(lines)
