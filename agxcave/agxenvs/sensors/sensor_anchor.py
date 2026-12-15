from __future__ import annotations

from typing import TYPE_CHECKING, cast

import agx
import agxRender
from agxPythonModules.agxRender.environment import simulation

if TYPE_CHECKING:
    from .sensor_anchor_cfg import SensorAnchorCfg


class SensorAnchor:
    def __init__(self, cfg: SensorAnchorCfg) -> None:
        """Creates an observer frame for a sensor to attach to."""
        cfg.validate()
        self._cfg = cfg

        self._observer_frame = self._make_observer_frame()
        simulation().add(self._observer_frame)

        if self.cfg.debug_vis:
            agxRender.createAxes(self._observer_frame.getFrame(), 1.0)

    @property
    def cfg(self) -> SensorAnchorCfg:
        return self._cfg

    @property
    def observer_frame(self) -> agx.ObserverFrame:
        """Observer frame to attach a sensor to."""
        return self._observer_frame

    @property
    def rigid_body(self) -> agx.RigidBody | None:
        """Return the nearest body in the anchor's frame hierarchy, or ``None`` for world."""
        frame: agx.Frame | None = self._observer_frame.getFrame()
        while frame is not None:
            body = frame.getRigidBody()
            if body is not None:
                return body
            frame = frame.getParent()
        return None

    def _make_observer_frame(self) -> agx.ObserverFrame:
        """Creates an observer frame relative to the source."""
        # The observer frame doesn't need a name since it isn't looked up by name.
        name = ""
        transform = _compose_transform(translation=self.cfg.sensor_offset, rotation=self.cfg.sensor_rotation)

        match self.cfg.source_type:
            case "body":
                source_name = cast(str, self.cfg.source_name)
                body = simulation().getRigidBody(source_name)
                if body is None:
                    raise RuntimeError(f"Rigid body {source_name!r} not found in simulation")

                return agx.ObserverFrame(name, body, transform)

            case "observer":
                source_name = cast(str, self.cfg.source_name)
                source = simulation().getObserverFrame(source_name)
                if source is None:
                    raise RuntimeError(f"Observer frame {source_name!r} not found in simulation")

                body = None
                observer_frame = agx.ObserverFrame(name, body, transform)
                observer_frame.setParentFrame(source.getFrame())
                return observer_frame

            case "world":
                body = None
                return agx.ObserverFrame(name, body, transform)

            case _:
                raise RuntimeError(f"Unsupported sensor anchor source type: {self.cfg.source_type!r}")


def _compose_transform(
    translation: tuple[float, float, float], rotation: tuple[float, tuple[float, float, float]]
) -> agx.AffineMatrix4x4:
    """Combines a translation and rotation into a transformation."""
    agx_translation = agx.Vec3(*translation)
    angle, axis = rotation
    agx_rotation = agx.Quat(angle, agx.Vec3(*axis))
    return agx.AffineMatrix4x4(agx_rotation, agx_translation)
