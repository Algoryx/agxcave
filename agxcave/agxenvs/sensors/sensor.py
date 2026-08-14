from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid circular import at runtime
    from agxcave.agxenvs.scene.interactive_scene import InteractiveScene
    from .sensor_cfg import SensorCfg


class Sensor(ABC):
    """
    Base class for implementing a sensor
    """

    def __init__(
        self,
        cfg: SensorCfg,
    ):
        self.cfg = cfg
        self._initialize_impl()  # delegate construction

    @abstractmethod
    def _initialize_impl(self):
        """
        Sub-classes must build their AGX sensor here and store any
        handles they need (e.g. `self._sensor = VirtualCameraSensor(...)`).
        """
        raise NotImplementedError

    # optional per-step hook – scene.update(dt) may call this
    def update(self, dt: float = 0.0):
        pass

    def bind_scene(self, scene: InteractiveScene) -> None:
        """Bind the sensor to its owning scene after all assets are constructed."""
        pass

    @property
    @abstractmethod
    def data(self):
        raise NotImplementedError

    def reset(self) -> None:
        """Reset episode-specific sensor state."""
        pass
