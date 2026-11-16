"""Ownership and lifecycle of an AGX observer frame and optional axes visual."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import agx
import agxOSG
from agxPythonModules.utils.environment import simulation, root

if TYPE_CHECKING:
    from .frame_cfg import FrameCfg


class Frame:
    def __init__(self, cfg: FrameCfg) -> None:
        cfg.validate()
        self.cfg = cfg
        self._sim = simulation()
        self._root = root()
        self._observer_frame: agx.ObserverFrame | None = agx.ObserverFrame(cfg.name)
        self._visual: agxOSG.osg.Group | None = None
        self.reset()
        self._sim.add(self.observer_frame)
        self.set_debug_vis(cfg.debug_vis)

    @property
    def observer_frame(self) -> agx.ObserverFrame:
        """Native frame, available until close()."""
        if self._observer_frame is None:
            raise RuntimeError("Frame is closed.")
        return self._observer_frame

    def get_position(self) -> agx.Vec3:
        return self.observer_frame.getPosition()

    def set_position(self, pos: tuple[float, float, float]) -> None:
        """Update the live world position while retaining orientation."""
        self.observer_frame.setPosition(agx.Vec3(*pos))

    def reset(self) -> None:
        """Restore the configured pose; scene reset events run afterward."""
        self.observer_frame.setTransform(agx.AffineMatrix4x4(agx.Quat(*self.cfg.rot), agx.Vec3(*self.cfg.pos)))

    def set_debug_vis(self, enabled: bool) -> None:
        """Show/hide axes without changing the live frame or creating it implicitly."""
        if self._observer_frame is None:
            return
        if enabled and self._root is not None and self._visual is None:
            # The ObserverFrame overload returns an OSG Group; the SWIG annotation
            # describes a different createVisual overload.
            self._visual = cast(
                agxOSG.osg.Group, agxOSG.createVisual(self.observer_frame, self._root, self.cfg.visual_scale)
            )
        elif not enabled and self._visual is not None and self._root is not None:
            self._root.removeChild(self._visual)
            self._visual = None

    def close(self) -> None:
        """Detach axes and remove the observer before simulation teardown; safe to repeat."""
        self.set_debug_vis(False)
        if self._observer_frame is not None:
            self._sim.remove(self._observer_frame)
            self._observer_frame = None
        self._root = None
