from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence, override

import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback

from ..mapping import (
    BinaryActionMapping,
    CylindricalActionMapping,
    PoseActionMapping,
    PositionActionMapping,
    ScalarActionMapping,
    ScaleModifierMapping,
)
from .control import KeyboardMappingContext

if TYPE_CHECKING:
    from .mapping_cfg import (
        KeyboardBinaryActionMappingCfg,
        KeyboardScalarActionMappingCfg,
        KeyboardScaleModifierMappingCfg,
    )


class KeyboardBinaryActionMapping(BinaryActionMapping):
    """Toggle retained +1/-1 commands with a single key."""

    cfg: KeyboardBinaryActionMappingCfg
    _context: KeyboardMappingContext

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()
        self._context.reserve_key(self.cfg.key)
        KeyboardCallback.bind(
            name=f"keyboard_{self.name}_toggle",
            key=self.cfg.key.value,
            callback=self._on_key_event,
            mode=KeyboardCallback.Mode.NATIVE,
        )

    def _on_key_event(self, event: KeyboardCallback.Data) -> None:
        if event.isKeyDown:
            self._toggle()

    @property
    @override
    def info(self) -> str:
        return f"Toggle -1/+1: {self.cfg.key.name}"


class KeyboardScalarActionMapping(ScalarActionMapping):
    """Class for mapping a pair of keys to a scalar action."""

    cfg: KeyboardScalarActionMappingCfg
    _context: KeyboardMappingContext

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self._bind_keys()

    @override
    def reset(self) -> None:
        self._value = 0.0
        self._increase_held = False
        self._decrease_held = False

    @property
    @override
    def values(self) -> Sequence[float]:
        if self.cfg.hold:
            direction = float(self._increase_held) - float(self._decrease_held)
            return (direction * self.cfg.increment * self._context.scaling,)
        return (self._value,)

    @property
    @override
    def info(self) -> str:
        return f"{self.cfg.key_decrease.name}/{self.cfg.key_increase.name}"

    def _bind_keys(self) -> None:
        """Attaches a callback to each key."""

        # Ensure keys are not already in use.
        self._context.reserve_key(self.cfg.key_increase)
        self._context.reserve_key(self.cfg.key_decrease)

        def increase_callback(event: KeyboardCallback.Data):
            self._key_callback(event, should_increase=True)

        def decrease_callback(event: KeyboardCallback.Data):
            self._key_callback(event, should_increase=False)

        KeyboardCallback.bind(
            name=f"keyboard_{self.name}_increase",
            key=self.cfg.key_increase.value,
            callback=increase_callback,
            mode=KeyboardCallback.Mode.NATIVE,
        )
        KeyboardCallback.bind(
            name=f"keyboard_{self.name}_decrease",
            key=self.cfg.key_decrease.value,
            callback=decrease_callback,
            mode=KeyboardCallback.Mode.NATIVE,
        )

    def _key_callback(self, event: KeyboardCallback.Data, should_increase: bool) -> None:
        if self.cfg.hold:
            if should_increase:
                self._increase_held = event.down
            else:
                self._decrease_held = event.down
            return
        if event.isKeyDown:
            direction = +1.0 if should_increase else -1.0
            value_unclipped = self._value + direction * self.cfg.increment * self._context.scaling
            min_value = self.cfg.min_value if self.cfg.min_value is not None else -math.inf
            max_value = self.cfg.max_value if self.cfg.max_value is not None else math.inf
            self._value = float(np.clip(value_unclipped, min_value, max_value))


class KeyboardPositionActionMapping(PositionActionMapping):
    """Class for mapping three pairs of keys to a position action."""


class KeyboardCylindricalActionMapping(CylindricalActionMapping):
    """Map three key pairs to a cylindrical position or velocity action."""


class KeyboardPoseActionMapping(PoseActionMapping):
    """Class for mapping six pairs of keys to a pose action."""


class KeyboardScaleModifierMapping(ScaleModifierMapping):
    """Class for mapping a key to a scale modifier."""

    cfg: KeyboardScaleModifierMappingCfg
    _context: KeyboardMappingContext

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self._bind_key()

    @property
    @override
    def _input_name(self) -> str:
        return self.cfg.key.name

    def _bind_key(self) -> None:
        """Attaches a callback to the key."""

        # Ensure key is not already in use.
        self._context.reserve_key(self.cfg.key)

        KeyboardCallback.bind(
            name=f"keyboard_{self.name}_increase",
            key=self.cfg.key.value,
            callback=self._key_callback,
            mode=KeyboardCallback.Mode.NATIVE,
        )

    def _key_callback(self, event: KeyboardCallback.Data) -> None:
        """Updates the state of the modifier."""

        match self.cfg.mode:
            case "hold":
                self._set_active(event.down)
            case "toggle":
                if event.isKeyDown:
                    self._toggle()
            case _:
                raise ValueError(f"Invalid mode: {self.cfg.mode}")
