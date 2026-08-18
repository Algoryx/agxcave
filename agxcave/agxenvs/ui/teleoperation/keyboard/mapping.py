from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import TYPE_CHECKING, override

import numpy as np
from agxPythonModules.utils.callbacks import KeyboardCallback

if TYPE_CHECKING:
    from .control_cfg import KeyboardControlCfg
    from .mapping_cfg import KeyboardMappingCfg


class KeyboardMapping(ABC):
    def __init__(self, cfg: KeyboardMappingCfg) -> None:
        self.cfg = cfg

    @abstractmethod
    def bind_keys(self, mapping_name: str) -> None:
        raise NotImplementedError()

    @property
    @abstractmethod
    def value(self) -> float:
        raise NotImplementedError()

    @property
    @abstractmethod
    def info(self) -> str:
        raise NotImplementedError()

    @abstractmethod
    def reset(self) -> None:
        raise NotImplementedError()


class KeyboardScalarKeyMapping(KeyboardMapping):
    cfg: KeyboardControlCfg.ScalarKeyMappingCfg

    @override
    def __init__(self, cfg: KeyboardControlCfg.ScalarKeyMappingCfg) -> None:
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
    def value(self) -> float:
        return self._value

    @property
    @override
    def info(self) -> str:
        raise NotImplementedError()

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
