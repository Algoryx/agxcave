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
    """Select +1/-1 with separate keys; release and repeated presses retain the command."""

    cfg: KeyboardBinaryActionMappingCfg
    _context: KeyboardMappingContext

    @override
    def _initialize_impl(self) -> None:
        self._context.reserve_key(self.cfg.key_positive)
        self._context.reserve_key(self.cfg.key_negative)
        KeyboardCallback.bind(
            name=f"keyboard_{self.name}_positive",
            key=self.cfg.key_positive.value,
            callback=lambda event: self._key_callback(event, positive=True),
        )
        KeyboardCallback.bind(
            name=f"keyboard_{self.name}_negative",
            key=self.cfg.key_negative.value,
            callback=lambda event: self._key_callback(event, positive=False),
        )

    def _key_callback(self, event: KeyboardCallback.Data, positive: bool) -> None:
        if event.down:
            self._set_inputs(positive=positive, negative=not positive)

    @property
    @override
    def info(self) -> str:
        return f"-1: {self.cfg.key_negative.name}, +1: {self.cfg.key_positive.name}"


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
        self._was_pressed = False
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
        )
        KeyboardCallback.bind(
            name=f"keyboard_{self.name}_decrease",
            key=self.cfg.key_decrease.value,
            callback=decrease_callback,
        )

    def _key_callback(self, event: KeyboardCallback.Data, should_increase: bool) -> None:
        if self.cfg.hold:
            if should_increase:
                self._increase_held = event.down
            else:
                self._decrease_held = event.down
            return
        if event.down:
            if not self._was_pressed:
                direction = +1.0 if should_increase else -1.0
                value_unclipped = self._value + direction * self.cfg.increment * self._context.scaling
                min_value = self.cfg.min_value if self.cfg.min_value is not None else -math.inf
                max_value = self.cfg.max_value if self.cfg.max_value is not None else math.inf
                value_clipped = float(np.clip(value_unclipped, min_value, max_value))
                self._value = value_clipped
                self._was_pressed = True
        else:
            self._was_pressed = False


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
        )

    def _key_callback(self, event: KeyboardCallback.Data) -> None:
        """Updates the state of the modifier."""

        is_pressed = event.down
        self._update(is_pressed)
