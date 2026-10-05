from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import agxCollide
import agxOSG
import agxSDK
from agxPythonModules.utils.environment import application, root, simulation

from agxcave.agxenvs.utils.deallocatable_step_event_listener import DeallocateableStepEventListener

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
        self._follow_viewer = None

        cam = self._app.getCameraData()
        cam.nearClippingPlane = self.cfg.near_clip
        cam.farClippingPlane = self.cfg.far_clip

        if self.cfg.fov is not None:
            cam.fieldOfView = self.cfg.fov

        if self.cfg.camera_mode == "orbit":
            self._app.applyCameraData(cam)
            self._set_orbit_camera()
            return
        elif self.cfg.origin_type == "world":
            cam.eye = agx.Vec3(*self.cfg.eye)
            cam.center = agx.Vec3(*self.cfg.center)
            cam.up = agx.Vec3(*self.cfg.up)

        elif self.cfg.origin_type in {"body", "observer"}:
            self._follow_viewer = FollowViewer(self._sim, self._app, self.cfg)
            self._sim.add(self._follow_viewer)
            cam.eye, cam.center, cam.up = self._follow_viewer.evaluate_cam()

        else:
            raise ValueError(f"Unknown origin_type {self.cfg.origin_type}")

        self._app.applyCameraData(cam)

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
        if self._follow_viewer is not None:
            self._follow_viewer.close()


class FollowViewer(DeallocateableStepEventListener):
    def __init__(self, sim, app, cfg) -> None:
        super().__init__(agxSDK.StepEventListener.POST_STEP)
        self._sim = sim
        self._app = app
        self._cfg = cfg

        self._ref_frame = None

        self._eye_local = agx.Vec3(*cfg.eye)
        self._center_local = agx.Vec3(*cfg.center)
        self._up_local = agx.Vec3(*cfg.up)

        if cfg.origin_type == "body":
            body = sim.getRigidBody(cfg.origin_name)
            if body is None:
                raise RuntimeError(f"Rigid body '{cfg.origin_name}' not found in simulation.")
            frame = body.getFrame()
        elif cfg.origin_type == "observer":
            observer_frame = sim.getObserverFrame(cfg.origin_name)
            if observer_frame is None:
                raise RuntimeError(f"Observer frame '{cfg.origin_name}' not found in simulation.")
            frame = observer_frame.getFrame()
        else:
            raise RuntimeError(f"Unsupported origin type for FollowViewer: {cfg.origin_type}")

        self._frame = frame

    def evaluate_cam(self) -> tuple[agx.Vec3, agx.Vec3, agx.Vec3]:
        eye = self._frame.transformPointToWorld(self._eye_local)
        center = self._frame.transformPointToWorld(self._center_local)
        up = self._frame.transformVectorToWorld(self._up_local)
        return eye, center, up

    def post(self, _):
        eye, center, up = self.evaluate_cam()

        cam = self._app.getCameraData()
        cam.eye = eye
        cam.center = center
        cam.up = up
        self._app.applyCameraData(cam)
