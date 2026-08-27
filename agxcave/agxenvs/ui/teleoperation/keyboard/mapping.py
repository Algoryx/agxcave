from __future__ import annotations

from abc import abstractmethod
import math
from typing import TYPE_CHECKING, Sequence, override

import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback

from agxcave.agxenvs.managers.action_manager import ActionTerm
from ..mapping import Mapping, PoseMapping, PositionMapping, ScalarMapping, ScaleModifierMapping
from .keys import get_key_name

if TYPE_CHECKING:
    from .mapping_cfg import (
        KeyboardScalarMappingCfg,
        KeyboardScaleModifierMappingCfg,
    )


class KeyboardMappingMixin:
    """Mixin for keyboard mapping.

    Inherit from this before other teleoperation classes.
    """

    def __init__(self, *args, **kwargs) -> None:
        # Pass along arguments to other inherited classes.
        super().__init__(*args, **kwargs)

    @abstractmethod
    def bind_keys(self, mapping_name: str) -> None:
        raise NotImplementedError()


class KeyboardScalarKeyMapping(KeyboardMappingMixin, ScalarMapping):
    def __init__(self, cfg: KeyboardScalarMappingCfg, action: ActionTerm) -> None:
        super().__init__(cfg, action)

        self.cfg: KeyboardScalarMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self._key_increase_name = get_key_name(self.cfg.key_increase)
        self._key_decrease_name = get_key_name(self.cfg.key_decrease)
        if self._key_increase_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key_increase} as increase key")
        if self._key_decrease_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key_decrease} as decrease key")

        self.reset()

    @override
    def reset(self) -> None:
        self._value = 0.0
        self._was_pressed = False

    @override
    def bind_keys(self, mapping_name: str) -> None:
        def increase_callback(event: KeyboardCallback.Data):
            self._update(event, should_increase=True)

        def decrease_callback(event: KeyboardCallback.Data):
            self._update(event, should_increase=False)

        KeyboardCallback.bind(
            name=f"keyboard_{mapping_name}_increase",
            key=self.cfg.key_increase,
            callback=increase_callback,
        )
        KeyboardCallback.bind(
            name=f"keyboard_{mapping_name}_decrease",
            key=self.cfg.key_decrease,
            callback=decrease_callback,
        )

    @property
    @override
    def values(self) -> Sequence[float]:
        return (self._value,)

    @property
    @override
    def info(self) -> str:
        return f"{self._key_decrease_name}/{self._key_increase_name}"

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
    @override
    def bind_keys(self, mapping_name: str) -> None:
        assert isinstance(self._x, KeyboardMappingMixin)
        assert isinstance(self._y, KeyboardMappingMixin)
        assert isinstance(self._z, KeyboardMappingMixin)
        self._x.bind_keys(f"{mapping_name}_x")
        self._y.bind_keys(f"{mapping_name}_y")
        self._z.bind_keys(f"{mapping_name}_z")


class KeyboardPoseMapping(KeyboardMappingMixin, PoseMapping):
    @override
    def bind_keys(self, mapping_name: str) -> None:
        assert isinstance(self._pos_x, KeyboardMappingMixin)
        assert isinstance(self._pos_y, KeyboardMappingMixin)
        assert isinstance(self._pos_z, KeyboardMappingMixin)
        self._pos_x.bind_keys(f"{mapping_name}_pos_x")
        self._pos_y.bind_keys(f"{mapping_name}_pos_y")
        self._pos_z.bind_keys(f"{mapping_name}_pos_z")

        assert isinstance(self._rot_x, KeyboardMappingMixin)
        assert isinstance(self._rot_y, KeyboardMappingMixin)
        assert isinstance(self._rot_z, KeyboardMappingMixin)
        self._rot_x.bind_keys(f"{mapping_name}_rot_x")
        self._rot_y.bind_keys(f"{mapping_name}_rot_y")
        self._rot_z.bind_keys(f"{mapping_name}_rot_z")


class KeyboardScaleModifierKeyMapping(KeyboardMappingMixin, ScaleModifierMapping):
    def __init__(self, cfg: KeyboardScaleModifierMappingCfg, action: None = None) -> None:
        super().__init__(cfg, action)

        self.cfg: KeyboardScaleModifierMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        key_name = get_key_name(self.cfg.key)
        if key_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key} as modifier key")
        self._key_name = key_name

    @override
    def reset(self) -> None:
        super().reset()

        self._was_pressed = False

    @override
    def bind_keys(self, mapping_name: str) -> None:
        KeyboardCallback.bind(
            name=f"keyboard_{mapping_name}_increase",
            key=self.cfg.key,
            callback=self._update,
        )

    @property
    @override
    def _input_name(self) -> str:
        return self._key_name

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
