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
            cam.eye, cam.center, cam.up = follow_viewer.evaluate_cam()

        else:
            raise ValueError(f"Unknown origin_type {self.cfg.origin_type}")

        self._app.applyCameraData(cam)


class FollowViewer(agxSDK.StepEventListener):
    def __init__(self, sim, app, cfg) -> None:
        super().__init__(agxSDK.StepEventListener.POST_STEP)
        self._sim = sim
        self._app = app
        self._cfg = cfg

        self._rb_follow = None

        eye_local = agx.Vec3(*cfg.eye)
        center_local = agx.Vec3(*cfg.center)
        up_local = agx.Vec3(*cfg.up)

        if cfg.origin_type == "body":
            body = sim.getRigidBody(cfg.origin_name)
            if body is None:
                raise RuntimeError(f"Rigid body '{cfg.origin_name}' not found in simulation.")
            frame = body.getFrame()
            self._rb_follow = body

        elif cfg.origin_type == "observer":
            observer_frame = sim.getObserverFrame(cfg.origin_name)
            if observer_frame is None:
                raise RuntimeError(f"Observer frame '{cfg.origin_name}' not found in simulation.")
            frame = observer_frame.getFrame()
            self._rb_follow = observer_frame.getRigidBody()
        else:
            raise RuntimeError(f"Unsupported origin type for FollowViewer: {cfg.origin_type}")

        eye_world = frame.transformPointToWorld(eye_local)
        center_world = frame.transformPointToWorld(center_local)
        up_world = frame.transformVectorToWorld(up_local)

        rb_frame = self._rb_follow.getFrame()
        self._eye_relative = rb_frame.transformPointToLocal(eye_world)
        self._forward_relative = rb_frame.transformVectorToLocal(
            (center_world - eye_world).normal()
        )
        self._up_relative = rb_frame.transformVectorToLocal(up_world)

    def evaluate_cam(self) -> tuple[agx.Vec3, agx.Vec3, agx.Vec3]:
        frame = self._rb_follow.getFrame()  # type: ignore[union-attr]
        eye = frame.transformPointToWorld(self._eye_relative)
        center = eye + frame.transformVectorToWorld(self._forward_relative)
        up = frame.transformVectorToWorld(self._up_relative)
        return eye, center, up

    def post(self, _):
        eye, center, up = self.evaluate_cam()

        cam = self._app.getCameraData()
        cam.eye = eye
        cam.center = center
        cam.up = up
        self._app.applyCameraData(cam)
