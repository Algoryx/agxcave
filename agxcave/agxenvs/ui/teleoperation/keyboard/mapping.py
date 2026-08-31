from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar, Sequence, override

import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback

from ..mapping import Mapping, PoseMapping, PositionMapping, ScalarMapping, ScaleModifierMapping
from .keys import RESERVED_KEYS, get_key_name

if TYPE_CHECKING:
    from .mapping_cfg import (
        KeyboardScalarMappingCfg,
        KeyboardScaleModifierMappingCfg,
    )


class KeyboardMappingMixin:
    """Mixin for keyboard mapping.

    Inherit from this before other teleoperation classes.
    """

    _mapped_keys: ClassVar[set[str | int]] = set()

    @classmethod
    def reserve_key(cls, key: str | int) -> None:
        """Raises error if key is already in use, either reserved or mapped."""

        if key in RESERVED_KEYS:
            raise ValueError(f"Cannot map key '{get_key_name(key)}': key is reserved.")
        elif key in cls._mapped_keys:
            raise ValueError(f"Cannot map key '{get_key_name(key)}': key is already mapped.")

        cls._mapped_keys.add(key)

    @classmethod
    def reset_reserved(cls):
        """Resets the stored mapped keys."""

        cls._mapped_keys = set()


class KeyboardScalarKeyMapping(KeyboardMappingMixin, ScalarMapping):
    """Class for mapping a pair of keys to a scalar."""

    cfg: KeyboardScalarMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self.reserve_key(self.cfg.key_increase)
        self.reserve_key(self.cfg.key_decrease)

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
            self._update(event, should_increase=True)

        def decrease_callback(event: KeyboardCallback.Data):
            self._update(event, should_increase=False)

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

    def _update(self, event: KeyboardCallback.Data, should_increase: bool) -> None:
        if event.down:
            if not self._was_pressed:
                direction = +1.0 if should_increase else -1.0
                value_unclipped = self._value + direction * self.cfg.increment * Mapping.scaling
                min_value = self.cfg.min_value if self.cfg.min_value is not None else -math.inf
                max_value = self.cfg.max_value if self.cfg.max_value is not None else math.inf
                value_clipped = float(np.clip(value_unclipped, min_value, max_value))
                self._value = value_clipped
                self._was_pressed = True
        else:
            self._was_pressed = False


class KeyboardPositionMapping(KeyboardMappingMixin, PositionMapping):
    """Class for mapping three pairs of keys to a position."""


class KeyboardPoseMapping(KeyboardMappingMixin, PoseMapping):
    """Class for mapping six pairs of keys to a pose."""


class KeyboardScaleModifierKeyMapping(KeyboardMappingMixin, ScaleModifierMapping):
    """Class for mapping a key to a scale modifier."""

    cfg: KeyboardScaleModifierMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

    @override
    def _initialize_impl(self) -> None:
        super()._initialize_impl()

        self.reserve_key(self.cfg.key)

        key_name = get_key_name(self.cfg.key)
        if key_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key} as modifier key")
        self._key_name = key_name

        self._bind_keys()

    @override
    def reset(self) -> None:
        super().reset()

        self._was_pressed = False

    @property
    @override
    def _input_name(self) -> str:
        return self._key_name

    def _bind_keys(self) -> None:
        KeyboardCallback.bind(
            name=f"keyboard_{self.name}_increase",
            key=self.cfg.key,
            callback=self._update,
        )

    def _update(self, event: KeyboardCallback.Data) -> None:
        """Updates the state of the modifier."""

        is_pressed = event.down

        match self.cfg.mode:
            case "hold":
                self._is_active = is_pressed

            case "toggle":
                if is_pressed and not self._was_pressed:
                    self._is_active = not self._is_active

            case _:
                raise ValueError(f"Invalid mode: {self.cfg.mode}")

        self._was_pressed = is_pressed
