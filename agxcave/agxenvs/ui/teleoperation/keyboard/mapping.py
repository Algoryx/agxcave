from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import TYPE_CHECKING, Sequence, override

import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback

if TYPE_CHECKING:
    from .mapping_cfg import KeyboardMappingCfg, KeyboardPositionKeyMappingCfg, KeyboardScalarKeyMappingCfg


class KeyboardMapping(ABC):
    def __init__(self, cfg: KeyboardMappingCfg) -> None:
        self.cfg = cfg

    @abstractmethod
    def bind_keys(self, mapping_name: str) -> None:
        raise NotImplementedError()

    @property
    @abstractmethod
    def value(self) -> Sequence[float]:
        raise NotImplementedError()

    @property
    @abstractmethod
    def info(self) -> str:
        raise NotImplementedError()

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError()


class KeyboardScalarKeyMapping(KeyboardMapping):
    cfg: KeyboardScalarKeyMappingCfg

    @override
    def __init__(self, cfg: KeyboardScalarKeyMappingCfg) -> None:
        super().__init__(cfg)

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
    def value(self) -> Sequence[float]:
        return (self._value,)

    @property
    @override
    def info(self) -> str:
        return f"Keys {self.cfg.key_increase}/{self.cfg.key_decrease}"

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


class KeyboardPositionKeyMapping(KeyboardMapping):
    cfg: KeyboardPositionKeyMappingCfg

    @override
    def __init__(self, cfg: KeyboardPositionKeyMappingCfg) -> None:
        super().__init__(cfg)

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
    def value(self) -> Sequence[float]:
        return (*self.x.value, *self.y.value, *self.z.value)

    @property
    @override
    def info(self) -> str:
        return (
            f"X-keys {self.cfg.x.key_increase}/{self.cfg.x.key_decrease}, "
            f"Y-keys {self.cfg.y.key_increase}/{self.cfg.y.key_decrease}, "
            f"Z-keys {self.cfg.z.key_increase}/{self.cfg.z.key_decrease}"
        )

    @override
    def reset(self) -> None:
        self.x.reset()
        self.y.reset()
        self.z.reset()
