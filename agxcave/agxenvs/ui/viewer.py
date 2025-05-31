# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from __future__ import annotations

from typing import TYPE_CHECKING

import agx, agxOSG, agxRender

from agxcave.agxenvs.sim.tools import sim as default_sim, app as default_app

if TYPE_CHECKING:
    from agxcave.agxenvs.common import ViewerCfg


class Viewer:
    def __init__(self, cfg: ViewerCfg, sim=None, app=None):
        self.cfg = cfg
        self.sim = sim or default_sim()
        # note: fix here—use default_app(), not default_sim() again
        self.app = app #or default_app()
        self._apply_camera()

    def _apply_camera(self):
        # grab and mutate the camera data
        cam = self.app.getCameraData()
        cam.eye               = agx.Vec3(*self.cfg.eye)
        cam.center            = agx.Vec3(*self.cfg.center)
        cam.up                = agx.Vec3(*self.cfg.up)
        cam.nearClippingPlane = self.cfg.near_clip
        cam.farClippingPlane  = self.cfg.far_clip

        if self.cfg.fov is not None:
            w, h = self.cfg.resolution
            cam.aspectRatio           = float(w) / float(h)
            cam.horizontalFieldOfView = self.cfg.fov * (agxRender.MATH_PI / 180.0)

        self.app.applyCameraData(cam)

    def render(self, step: int):
        """Advance one graphics step every `render_every` sim steps."""
        if step % self.cfg.render_every == 0:
            # if you want to both step sim+draw, use:
            self.app.executeOneStepWithGraphics(None)