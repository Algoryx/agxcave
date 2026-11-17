"""AGX observer frame that lives until simulation teardown, with optional axes."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import agx
import agxOSG
from agxPythonModules.utils.environment import simulation, root

from agxcave.agxenvs.utils.agx_math import AgxPose

if TYPE_CHECKING:
    from .frame_cfg import FrameCfg


class Frame:
    """A configured observer frame valid for the lifetime of its simulation."""

    def __init__(self, cfg: FrameCfg) -> None:
        cfg.validate()
        self.cfg = cfg
        self._root: agxOSG.osg.Group = root()
        self.observer_frame: agx.ObserverFrame = agx.ObserverFrame(cfg.name)
        self._visual: agxOSG.osg.Group | None = None
        self.reset()
        simulation().add(self.observer_frame)
        self.set_debug_vis(cfg.debug_vis)

    def get_position(self) -> agx.Vec3:
        return self.observer_frame.getPosition()

    def set_position(self, pos: tuple[float, float, float]) -> None:
        """Update the live world position while retaining orientation."""
        self.observer_frame.setPosition(agx.Vec3(*pos))

    def get_pose(self) -> AgxPose:
        """Return the world-space pose as (rotation, position)."""
        return self.observer_frame.getRotation(), self.observer_frame.getPosition()

    def set_pose(self, pose: AgxPose) -> None:
        """Set the world-space pose from (rotation, position)."""
        rotation, position = pose
        self.observer_frame.setTransform(agx.AffineMatrix4x4(rotation, position))

    def reset(self) -> None:
        """Restore the configured pose; scene reset events run afterward."""
        self.set_pose((agx.Quat(*self.cfg.rot), agx.Vec3(*self.cfg.pos)))

    def set_debug_vis(self, enabled: bool) -> None:
        """Show/hide axes without changing the live frame or creating it implicitly."""
        if enabled and self._visual is None:
            # The ObserverFrame overload returns an OSG Group; the SWIG annotation
            # describes a different createVisual overload.
            self._visual = cast(
                agxOSG.osg.Group, agxOSG.createVisual(self.observer_frame, self._root, self.cfg.visual_scale)
            )
        elif not enabled and self._visual is not None:
            self._root.removeChild(self._visual)
            self._visual = None
