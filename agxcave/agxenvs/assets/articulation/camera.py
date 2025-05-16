import agx, agxOSG, agxRender
from agxPythonModules.utils.environment import application

class Camera:
    def __init__(self, sim, cfg):
        """
        Attach a camera to the global AGX ExampleApplication.
        """
        self.sim = sim
        self.cfg = cfg
        self.app = application()  # must already be initialized

        # apply initial settings
        cam = self.app.getCameraData()
        cam.eye                 = agx.Vec3(*cfg.eye)
        cam.center              = agx.Vec3(*cfg.center)
        cam.up                  = agx.Vec3(*cfg.up)
        cam.nearClippingPlane   = cfg.near_clip
        cam.farClippingPlane    = cfg.far_clip

        if cfg.fov is not None:
            # aspect ratio and FOV
            w,h = cfg.resolution
            cam.aspectRatio            = float(w)/float(h)
            cam.horizontalFieldOfView  = cfg.fov * (agxRender.MATH_PI/180.0)

        self.app.applyCameraData(cam)

    def render(self, sim_step: int) -> None:
        """
        Call each sim.step; AGX will only actually draw when this returns True.
        """
        if sim_step % self.cfg.render_every == 0:
            # tell AGX to draw one frame
            self.app.executeOneStepWithGraphics(None)
