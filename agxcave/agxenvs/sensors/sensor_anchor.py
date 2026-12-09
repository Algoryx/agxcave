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

    def _make_observer_frame(self) -> agx.ObserverFrame:
        """Creates an observer frame relative to the source."""
        T_source_to_sensor = _compose_transform(translation=self.cfg.sensor_offset, rotation=self.cfg.sensor_rotation)

        match self.cfg.source_type:
            case "body":
                source_name = cast(str, self.cfg.source_name)
                source = simulation().getRigidBody(source_name)
                if source is None:
                    raise RuntimeError(f"Rigid body {source_name!r} not found in simulation")

                observer_frame_body = source
                observer_frame_transform = T_source_to_sensor

            case "observer":
                source_name = cast(str, self.cfg.source_name)
                source = simulation().getObserverFrame(source_name)
                if source is None:
                    raise RuntimeError(f"Observer frame {source_name!r} not found in simulation")

                observer_frame_body = source.getRigidBody()
                if observer_frame_body is not None:
                    T_body_to_source = source.getLocalTransform()
                    T_body_to_sensor = T_source_to_sensor * T_body_to_source
                    observer_frame_transform = T_body_to_sensor
                else:
                    T_world_to_source = source.getTransform()
                    T_world_to_sensor = T_source_to_sensor * T_world_to_source
                    observer_frame_transform = T_world_to_sensor

            case "world":
                observer_frame_body = None
                observer_frame_transform = T_source_to_sensor

            case _:
                raise RuntimeError(f"Unsupported sensor anchor source type: {self.cfg.source_type!r}")

        # The observer frame doesn't need a name since the observer frame isn't looked up by name.
        observer_frame_name = ""
        observer_frame = agx.ObserverFrame(observer_frame_name, observer_frame_body, observer_frame_transform)
        return observer_frame


def _compose_transform(
    translation: tuple[float, float, float], rotation: tuple[float, tuple[float, float, float]]
) -> agx.AffineMatrix4x4:
    """Combines a translation and rotation into a transformation."""
    agx_translation = agx.Vec3(*translation)
    angle, axis = rotation
    agx_rotation = agx.Quat(angle, agx.Vec3(*axis))
    return agx.AffineMatrix4x4(agx_rotation, agx_translation)
