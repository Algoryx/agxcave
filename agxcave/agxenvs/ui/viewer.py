# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import TYPE_CHECKING

import agx
import agxSDK
from agxPythonModules.utils.environment import simulation, application, root

if TYPE_CHECKING:
    from agxcave.agxenvs.common import ViewerCfg
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv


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

        elif self.cfg.origin_type == "asset_body":
            follow_viewer = FollowViewer(self._sim, self._app, self.cfg )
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
        self.asset_body = sim.getRigidBody(cfg.body_name)

    def evaluate_cam(self) -> tuple[agx.Vec3, agx.Vec3]:
        eye = self.asset_body.getCmFrame().transformPointToWorld(agx.Vec3(*self._cfg.eye))
        center = self.asset_body.getCmFrame().transformPointToWorld(agx.Vec3(*self._cfg.center))
        return eye, center

    def pre(self, _):
        eye, center = self.evaluate_cam()

        cam = self._app.getCameraData()
        cam.eye = eye
        cam.center = center
        self._app.applyCameraData(cam)
