from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import agxSDK
from agxPythonModules.utils.environment import simulation, application, root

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

        cam = self._app.getCameraData()
        cam.nearClippingPlane = self.cfg.near_clip
        cam.farClippingPlane = self.cfg.far_clip

        if self.cfg.fov is not None:
            cam.fieldOfView = self.cfg.fov

        if self.cfg.origin_type == "world":
            cam.eye = agx.Vec3(*self.cfg.eye)
            cam.center = agx.Vec3(*self.cfg.center)
            cam.up = agx.Vec3(*self.cfg.up)

        elif self.cfg.origin_type in {"body", "observer"}:
            follow_viewer = FollowViewer(self._sim, self._app, self.cfg)
            self._sim.add(follow_viewer)
            cam.eye, cam.center = follow_viewer.evaluate_cam()

        else:
            raise ValueError(f"Unknown origin_type {self.cfg.origin_type}")

        self._app.applyCameraData(cam)


class FollowViewer(agxSDK.StepEventListener):
    def __init__(self, sim, app, cfg) -> None:
        super().__init__()
        self._sim = sim
        self._app = app
        self._cfg = cfg
        self.body = None
        self.observer_frame = None

        if cfg.origin_type == "body":
            self.body = sim.getRigidBody(cfg.origin_name)
            if self.body is None:
                raise RuntimeError(f"Rigid body '{cfg.origin_name}' not found in simulation.")
        elif cfg.origin_type == "observer":
            self.observer_frame = sim.getObserverFrame(cfg.origin_name)
            if self.observer_frame is None:
                raise RuntimeError(f"Observer frame '{cfg.origin_name}' not found in simulation.")

    def evaluate_cam(self) -> tuple[agx.Vec3, agx.Vec3]:
        if self._cfg.origin_type == "body":
            frame = self.body.getCmFrame()  # type: ignore[union-attr]
        elif self._cfg.origin_type == "observer":
            frame = self.observer_frame.getFrame()  # type: ignore[union-attr]
        else:
            raise RuntimeError(f"Unsupported origin type for FollowViewer: {self._cfg.origin_type}")

        eye = frame.transformPointToWorld(agx.Vec3(*self._cfg.eye))
        center = frame.transformPointToWorld(agx.Vec3(*self._cfg.center))
        return eye, center

    def pre(self, _):
        eye, center = self.evaluate_cam()

        cam = self._app.getCameraData()
        cam.eye = eye
        cam.center = center
        self._app.applyCameraData(cam)
