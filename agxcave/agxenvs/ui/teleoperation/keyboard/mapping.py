from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence, override

import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback

from ..mapping import PoseMapping, PositionMapping, ScalarMapping, ScaleModifierMapping
from .keys import get_key_name

if TYPE_CHECKING:
    from .control import KeyboardMappingContext  # noqa: F401 - referenced by generic base forward references
    from .mapping_cfg import (  # noqa: F401 - referenced by generic base forward references
        KeyboardPoseMappingCfg,
        KeyboardPositionMappingCfg,
        KeyboardScalarMappingCfg,
        KeyboardScaleModifierMappingCfg,
    )


class KeyboardScalarKeyMapping(ScalarMapping["KeyboardScalarMappingCfg", "KeyboardMappingContext"]):
    """Class for mapping a pair of keys to a scalar action."""

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # Ensure keys are not already in use.
        self._context.reserve_key(self.cfg.key_increase)
        self._context.reserve_key(self.cfg.key_decrease)

        self._key_increase_name = get_key_name(self.cfg.key_increase)
        self._key_decrease_name = get_key_name(self.cfg.key_decrease)
        if self._key_increase_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key_increase} as increase key")
        if self._key_decrease_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key_decrease} as decrease key")

        self._bind_keys()

    @override
    def reset(self) -> None:
        self._value = 0.0
        self._was_pressed = False

    @property
    @override
    def values(self) -> Sequence[float]:
        return (self._value,)

    @property
    @override
    def info(self) -> str:
        return f"{self._key_decrease_name}/{self._key_increase_name}"

    def _bind_keys(self) -> None:
        def increase_callback(event: KeyboardCallback.Data):
            self._key_callback(event, should_increase=True)

        def decrease_callback(event: KeyboardCallback.Data):
            self._key_callback(event, should_increase=False)

        KeyboardCallback.bind(
            name=f"keyboard_{self.name}_increase",
            key=self.cfg.key_increase,
            callback=increase_callback,
        )
        KeyboardCallback.bind(
            name=f"keyboard_{self.name}_decrease",
            key=self.cfg.key_decrease,
            callback=decrease_callback,
        )

    def _key_callback(self, event: KeyboardCallback.Data, should_increase: bool) -> None:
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


class KeyboardPositionMapping(PositionMapping["KeyboardPositionMappingCfg", "KeyboardMappingContext"]):
    """Class for mapping three pairs of keys to a position action."""


class KeyboardPoseMapping(PoseMapping["KeyboardPoseMappingCfg", "KeyboardMappingContext"]):
    """Class for mapping six pairs of keys to a pose action."""


class KeyboardScaleModifierKeyMapping(
    ScaleModifierMapping["KeyboardScaleModifierMappingCfg", "KeyboardMappingContext"]
):
    """Class for mapping a key to a scale modifier."""

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        # Ensure key is not already in use.
        self._context.reserve_key(self.cfg.key)

        key_name = get_key_name(self.cfg.key)
        if key_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key} as modifier key")
        self._key_name = key_name

        self._bind_keys()

    @property
    @override
    def _input_name(self) -> str:
        return self._key_name

    def _bind_keys(self) -> None:
        KeyboardCallback.bind(
            name=f"keyboard_{self.name}_increase",
            key=self.cfg.key,
            callback=self._key_callback,
        )

    def _key_callback(self, event: KeyboardCallback.Data) -> None:
        """Updates the state of the modifier."""

        is_pressed = event.down
        self._update(is_pressed)
