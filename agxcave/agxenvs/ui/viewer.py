from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import agxCollide
import agxOSG
from agxPythonModules.utils.environment import application, root, simulation

if TYPE_CHECKING:
    from agxcave.agxenvs.common import ViewerCfg


class Viewer:
    def __init__(
        self,
        cfg: ViewerCfg,
    ) -> None:
        self.cfg = cfg
        self._sim = simulation()
        self._app = application()
        self._root = root()
        self._orbit_marker = None
        self._orbit_marker_node = None

        cam = self._app.getCameraData()
        cam.nearClippingPlane = self.cfg.near_clip
        cam.farClippingPlane = self.cfg.far_clip

        if self.cfg.fov is not None:
            cam.fieldOfView = self.cfg.fov

        camera_mode = self._resolve_camera_mode()
        if camera_mode == "orbit":
            self._app.applyCameraData(cam)
            self._set_orbit_camera()
            return

        self._set_free_camera_pose(cam)

        self._app.applyCameraData(cam)

    def _resolve_camera_mode(self) -> str:
        if self.cfg.camera_mode != "auto":
            return self.cfg.camera_mode
        return "free" if self.cfg.origin_type == "world" else "orbit"

    def _set_free_camera_pose(self, cam) -> None:
        if self.cfg.origin_type == "world":
            cam.eye = agx.Vec3(*self.cfg.eye)
            cam.center = agx.Vec3(*self.cfg.center)
            cam.up = agx.Vec3(*self.cfg.up)
            return

        frame = self._get_origin_frame()
        cam.eye = frame.transformPointToWorld(agx.Vec3(*self.cfg.eye))
        cam.center = frame.transformPointToWorld(agx.Vec3(*self.cfg.center))
        cam.up = frame.transformVectorToWorld(agx.Vec3(*self.cfg.up))

    def _set_orbit_camera(self) -> None:
        """Configure an interactive orbit camera centered on the configured origin frame."""
        marker = agxCollide.Geometry(agxCollide.Sphere(0.001))
        marker.setEnableCollisions(False)
        if self.cfg.origin_type != "world":
            marker.setParentFrame(self._get_origin_frame())
        self._sim.add(marker)

        marker_node = agxOSG.createVisual(marker, self._root)
        agxOSG.setAlpha(marker_node, 0.0)
        agxOSG.setOrbitCamera(
            self._app.getViewer(),
            marker_node,
            agx.Vec3(*self.cfg.eye),
            agx.Vec3(*self.cfg.center),
            agx.Vec3(*self.cfg.up),
        )

        # AGX's orbit manipulator keeps the node as its target. Retain the
        # geometry and node as well for the viewer's lifetime.
        self._orbit_marker = marker
        self._orbit_marker_node = marker_node

    def _get_origin_frame(self):
        if self.cfg.origin_type == "body":
            body = self._sim.getRigidBody(self.cfg.origin_name)
            if body is None:
                raise RuntimeError(f"Rigid body '{self.cfg.origin_name}' not found in simulation.")
            return body.getFrame()

        if self.cfg.origin_type == "observer":
            observer = self._sim.getObserverFrame(self.cfg.origin_name)
            if observer is None:
                raise RuntimeError(f"Observer frame '{self.cfg.origin_name}' not found in simulation.")
            return observer.getFrame()

        raise ValueError(f"Unknown origin_type {self.cfg.origin_type}")

    def _set_orbit_camera(self) -> None:
        """Configure an interactive orbit camera centered on the configured body."""
        body = self._sim.getRigidBody(self.cfg.origin_name)
        if body is None:
            raise RuntimeError(f"Rigid body '{self.cfg.origin_name}' not found in simulation.")

        marker = agxCollide.Geometry(agxCollide.Sphere(0.001))
        marker.setEnableCollisions(False)
        body.add(marker)
        self._sim.add(marker)

        marker_node = agxOSG.createVisual(marker, self._root)
        agxOSG.setOrbitCamera(
            self._app.getViewer(),
            marker_node,
            agx.Vec3(*self.cfg.eye),
            agx.Vec3(*self.cfg.center),
            agx.Vec3(*self.cfg.up),
        )

        # AGX's orbit manipulator keeps the node as its target. Retain the
        # geometry and node as well for the viewer's lifetime.
        self._orbit_marker = marker
        self._orbit_marker_node = marker_node

    def close(self) -> None:
        self._orbit_marker = None
        self._orbit_marker_node = None
