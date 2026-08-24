from __future__ import annotations

from abc import abstractmethod
import math
from typing import TYPE_CHECKING, Sequence, override

import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback

from ..mapping import TeleoperationMapping
from .keys import get_key_name

if TYPE_CHECKING:
    from .mapping_cfg import KeyboardPoseMappingCfg, KeyboardPositionMappingCfg, KeyboardScalarKeyMappingCfg


class KeyboardMapping(TeleoperationMapping):
    """Base class for keyboard mapping."""

    @abstractmethod
    def bind_keys(self, mapping_name: str) -> None:
        raise NotImplementedError()

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError()


class KeyboardScalarKeyMapping(KeyboardMapping):
    @override
    def __init__(self, cfg: KeyboardScalarKeyMappingCfg) -> None:
        super().__init__(cfg)

        self.cfg: KeyboardScalarKeyMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.key_increase_name = get_key_name(self.cfg.key_increase)
        self.key_decrease_name = get_key_name(self.cfg.key_decrease)
        if self.key_increase_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key_increase} as increase key")
        if self.key_decrease_name is None:
            raise ValueError(f"Cannot assign unknown key {self.cfg.key_decrease} as decrease key")

        self.reset()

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
        return f"{self.key_decrease_name}/{self.key_increase_name}"

    @override
    def reset(self) -> None:
        self._value = 0.0
        self._is_pressed = False

    def _update(self, event: KeyboardCallback.Data, should_increase: bool) -> None:
        if event.down:
            if not self._is_pressed:
                direction = +1.0 if should_increase else -1.0
                value_unclipped = self._value + direction * self.cfg.increment
                min_value = self.cfg.min_value if self.cfg.min_value is not None else -math.inf
                max_value = self.cfg.max_value if self.cfg.max_value is not None else math.inf
                value_clipped = float(np.clip(value_unclipped, min_value, max_value))
                self._value = value_clipped
                self._is_pressed = True
        else:
            self._is_pressed = False


class KeyboardPositionMapping(KeyboardMapping):
    @override
    def __init__(self, cfg: KeyboardPositionMappingCfg) -> None:
        super().__init__(cfg)

        self.cfg: KeyboardPositionMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.x = self.cfg.x.class_type(self.cfg.x)
        self.y = self.cfg.y.class_type(self.cfg.y)
        self.z = self.cfg.z.class_type(self.cfg.z)

        self.reset()

    @override
    def bind_keys(self, mapping_name: str) -> None:
        self.x.bind_keys(f"{mapping_name}_x")
        self.y.bind_keys(f"{mapping_name}_y")
        self.z.bind_keys(f"{mapping_name}_z")

    @property
    @override
    def values(self) -> Sequence[float]:
        return (*self.x.values, *self.y.values, *self.z.values)

    @property
    @override
    def info(self) -> str:
        return f"x: {self.x.info}, y: {self.y.info}, z: {self.z.info}"

    @override
    def reset(self) -> None:
        self.x.reset()
        self.y.reset()
        self.z.reset()


class KeyboardPoseMapping(KeyboardMapping):
    @override
    def __init__(self, cfg: KeyboardPoseMappingCfg) -> None:
        super().__init__(cfg)

        self.cfg: KeyboardPoseMappingCfg  # pyright: ignore[reportIncompatibleVariableOverride]

        self.pos_x = self.cfg.pos_x.class_type(self.cfg.pos_x)
        self.pos_y = self.cfg.pos_y.class_type(self.cfg.pos_y)
        self.pos_z = self.cfg.pos_z.class_type(self.cfg.pos_z)

        self.rot_x = self.cfg.rot_x.class_type(self.cfg.rot_x)
        self.rot_y = self.cfg.rot_y.class_type(self.cfg.rot_y)
        self.rot_z = self.cfg.rot_z.class_type(self.cfg.rot_z)

        self.reset()

    @override
    def bind_keys(self, mapping_name: str) -> None:
        self.pos_x.bind_keys(f"{mapping_name}_pos_x")
        self.pos_y.bind_keys(f"{mapping_name}_pos_y")
        self.pos_z.bind_keys(f"{mapping_name}_pos_z")

        self.rot_x.bind_keys(f"{mapping_name}_rot_x")
        self.rot_y.bind_keys(f"{mapping_name}_rot_y")
        self.rot_z.bind_keys(f"{mapping_name}_rot_z")

    @property
    @override
    def values(self) -> Sequence[float]:
        return (
            *self.pos_x.values,
            *self.pos_y.values,
            *self.pos_z.values,
            *self.rot_x.values,
            *self.rot_y.values,
            *self.rot_z.values,
        )

    @property
    @override
    def info(self) -> str:
        return (
            f"pos_x: {self.pos_x.info}, pos_y: {self.pos_y.info}, pos_z: {self.pos_z.info}, "
            f"rot_x: {self.rot_x.info}, rot_y: {self.rot_y.info}, rot_z: {self.rot_z.info}"
        )

    @override
    def reset(self) -> None:
        self.pos_x.reset()
        self.pos_y.reset()
        self.pos_z.reset()

        self.rot_x.reset()
        self.rot_y.reset()
        self.rot_z.reset()
