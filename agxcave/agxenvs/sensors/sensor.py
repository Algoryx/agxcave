from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # avoid circular import at runtime
    import agxSensor

    from .sensor_cfg import SensorCfg


# Absolute tolerance in simulation seconds for sampling boundaries.
_SAMPLING_TIME_TOLERANCE = 1e-12


class Sensor(ABC):
    """
    Base class for implementing a sensor
    """

    def __init__(
        self,
        cfg: SensorCfg,
    ):
        cfg.validate()
        self.cfg = cfg
        self._elapsed_since_update = 0.0
        self._is_outdated = True
        self._initialize_impl()  # delegate construction

    @abstractmethod
    def _initialize_impl(self):
        """
        Sub-classes must build their AGX sensor here and store any
        handles they need (e.g. `self._sensor = VirtualCameraSensor(...)`).
        """
        raise NotImplementedError

    def attach_scene_geometry(self, register_geometry: Callable[[agxSensor.Environment], None]) -> None:
        """Supply the owning scene's geometry registration.

        Sensors that use the sensor environment should call the supplied
        callback before using the sensor environment to ensure all geometry is
        visible to it.
        """

    def update(self, dt: float = 0.0, force_recompute: bool = False) -> None:
        """Advance simulation time and mark buffers due for a lazy refresh.

        force_recompute refreshes due buffers immediately instead of waiting
        for data access. It does not bypass update_period. Late refreshes retain
        the sampling schedule, skipping missed periods.
        """
        self._elapsed_since_update += dt
        # Allow for floating-point rounding at the sampling boundary.
        if self._elapsed_since_update + _SAMPLING_TIME_TOLERANCE >= self.cfg.update_period:
            self._is_outdated = True
        if force_recompute:
            self._update_outdated_buffers()

    def _update_outdated_buffers(self) -> None:
        """Refresh once when due. Buffered sensors call this from their data property."""
        if self._is_outdated:
            self._update_buffers_impl()
            self._mark_buffers_updated()

    def _mark_buffers_updated(self) -> None:
        """Record a successful refresh while preserving the sampling schedule."""
        period = self.cfg.update_period
        if period > 0.0:
            remainder = self._elapsed_since_update % period
            self._elapsed_since_update = 0.0 if period - remainder <= _SAMPLING_TIME_TOLERANCE else remainder
        else:
            self._elapsed_since_update = 0.0
        self._is_outdated = False

    @abstractmethod
    def _update_buffers_impl(self) -> None:
        """Refresh the sensor's cached readings without performing timing checks."""
        raise NotImplementedError

    @property
    @abstractmethod
    def data(self):
        raise NotImplementedError

    def reset(self) -> None:
        """Reset episode-specific sensor state."""
        self._elapsed_since_update = 0.0
        self._is_outdated = True

    def sync_to_mount(self) -> None:
        """Sync the sensor to its parent after reset events and before relaxation."""

    def reset_after_relaxation(self, steps: int) -> None:
        """Invalidate any setup readings before sampling the initial observations."""
        self.reset()

    def prepare_initial_observation(self, render: Callable[[], None]) -> None:
        """Prepare sensors to sample the settled state after reset.

        Called only when rendering is enabled. The default implementation does
        nothing. Camera sensors use this hook to request a fresh image when
        their data is first read. The render callback draws the current state
        without advancing physics.
        """

    def close(self) -> None:
        """Release resources that are not automatically garbage collected, e.g. AGX StepEventListeners."""
        pass
