# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

# Camera sensor that is either fixed or follows a body.

from __future__ import annotations

from typing import TYPE_CHECKING, cast
import agx
from agxPythonModules.sensors.camera_sensors import (
    VirtualCameraSensor,
    VirtualCameraSensorRBFollower,
)
from agxPythonModules.utils.environment import simulation
import numpy as np
from agxcave.agxenvs.sensors.sensor import Sensor

if TYPE_CHECKING:
    from .camera_sensor_cfg import CameraSensorCfg


class CameraSensor(Sensor):
    """
    Camera sensor that follows a rigid body frame
    • If cfg.depth_camera == False  → captures RGB,   returns (H, W, 3)
      uint8
    • If cfg.depth_camera == True   → captures depth, returns (H, W)
      float32
    """

    cfg: CameraSensorCfg
    camera: VirtualCameraSensor

    def __init__(self, cfg: CameraSensorCfg):
        super().__init__(cfg)
        self._frame = None
        self.follower = None
        self._frame_initialized = False
        self._camera_initialized = False

        self._zero_rgb = np.zeros((cfg.height, cfg.width, 3), np.uint8)
        self._zero_depth = np.zeros((cfg.height, cfg.width), np.float32)
        self._latest_frame = (self._zero_depth if cfg.depth_camera else self._zero_rgb).copy()

        # Precompute local offsets (Vec3) once
        self._eye_local = agx.Vec3(*cfg.eye_relative)
        self._center_local = agx.Vec3(*cfg.center_relative)
        self._up_local = agx.Vec3(*cfg.up)

    def _initialize_impl(self):
        # Don't create the VirtualCameraSensor immediately - defer until first access
        # Defer rigid body following setup until later
        pass

    def _ensure_camera_created(self):
        """Create the VirtualCameraSensor if not already created"""
        if self._camera_initialized:
            return

            # Create the virtual camera with initial position
        self.camera = VirtualCameraSensor(
            width=self.cfg.width,
            height=self.cfg.height,
            eye=self._eye_local,
            center=self._center_local,
            up=self._up_local,
            fovy=self.cfg.fovy,
            near=self.cfg.near,
            far=self.cfg.far,
            depth_camera=self.cfg.depth_camera,
        )
        self._camera_initialized = True

        # create hud
        if getattr(self.cfg, "show_in_viewer", False):
            self.camera.create_hud_for_camera_image()

    def _setup_frame_following(self):
        """Setup frame following after the simulation is fully initialized"""
        if self._frame_initialized:
            return

        sim = simulation()

        if self.cfg.origin_type == "body":
            # Get the rigid body to follow
            src = sim.getRigidBody(cast(str, self.cfg.origin_name))
            if src is None:
                raise ValueError(f"Rigid body '{self.cfg.origin_name}' not found in the simulation. ")
            rigid_body = src

        elif self.cfg.origin_type == "observer":
            src = sim.getObserverFrame(cast(str, self.cfg.origin_name))
            if src is None:
                raise RuntimeError(f"Observer frame: {self.cfg.origin_name} not in simulation")
            rigid_body = src.getRigidBody()
            if rigid_body is None:
                raise RuntimeError(f"Observer frame: {self.cfg.origin_name} is not attached to a rigid body")

        else:
            raise RuntimeError(f"Unsupported origin type: {self.cfg.origin_type}")

        # Get the frame to compute initial world positions
        frame = src.getFrame()

        # Transform relative positions to world coordinates for
        # initial setup
        eye_world = frame.transformPointToWorld(self._eye_local)
        center_world = frame.transformPointToWorld(self._center_local)
        up_world = frame.transformVectorToWorld(self._up_local)

        # Create the follower that will update camera position each frame
        self.follower = VirtualCameraSensorRBFollower(
            self.camera,
            eye=eye_world,
            center=center_world,
            up=up_world,
            rb_follow=rigid_body,
        )

        # Add the follower to the simulation as a step event listener
        simulation().add(self.follower)
        self._frame_initialized = True

    @property
    def data(self) -> np.ndarray:
        """Return the cached frame, sampling once on first access after reset.

        update_period controls buffer sampling, not rendering. A fresh image
        is only available when the simulation has rendered the camera.
        """
        self._update_outdated_buffers()
        return self._latest_frame

    def _update_buffers_impl(self) -> None:
        # AGX may reuse its image memory between renders. Own the cached sample.
        self._latest_frame = self._read_frame().copy()

    def _read_frame(self) -> np.ndarray:
        """
        Return latest RGB or depth frame
        """
        self._ensure_camera_created()
        if self.cfg.origin_type in {"body", "observer"}:
            self._setup_frame_following()

        if not self._camera_initialized:
            return self._zero_depth if self.cfg.depth_camera else self._zero_rgb

        img = self.camera.image
        if img is None or getattr(img, "size", 0) == 0:
            return self._zero_depth if self.cfg.depth_camera else self._zero_rgb

        # AGX exposes depth with a trailing singleton channel; our API is (H, W).
        if self.cfg.depth_camera and img.ndim == 3:
            return img[..., 0]
        return img
