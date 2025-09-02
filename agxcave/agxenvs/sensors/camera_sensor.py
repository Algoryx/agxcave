# Camera sensor that follows the excavator bucket frame
# Based on agxcave.agxenvs.sensors.camara_sensor but with rigid body
# following capability

from __future__ import annotations

from typing import TYPE_CHECKING
import agx
from agxPythonModules.sensors.camera_sensors import (
    VirtualCameraSensor,
    VirtualCameraSensorRBFollower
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

    def __init__(self, cfg: CameraSensorCfg, sim=None):
        super().__init__(cfg, sim)
        self._frame = None
        self.follower = None
        self._frame_initialized = False

    def _initialize_impl(self):
        # Don't create the VirtualCameraSensor immediately - defer until
        # first access
        self.camera = None
        self._camera_initialized = False
        # Defer rigid body following setup until later
        self.follower = None
        self._frame_initialized = False

    def _ensure_camera_created(self):
        """Create the VirtualCameraSensor if not already created"""
        if not self._camera_initialized:
            # Create the virtual camera with initial position
            initial_eye = agx.Vec3(*self.cfg.eye_relative)
            initial_center = agx.Vec3(*self.cfg.center_relative)

            self.camera = VirtualCameraSensor(
                width=self.cfg.width,
                height=self.cfg.height,
                eye=initial_eye,
                center=initial_center,
                up=agx.Vec3(*self.cfg.up),
                fovy=self.cfg.fovy,
                near=self.cfg.near,
                far=self.cfg.far,
                depth_camera=self.cfg.depth_camera
            )
            self._camera_initialized = True

    def _setup_frame_following(self):
        """Setup frame following after the simulation is fully
        initialized"""
        if self._frame_initialized:
            return

        try:
            # Get the rigid body to follow
            observer_frame = simulation().getObserver(self.cfg.frame_name)
            if observer_frame is None:
                # Frame not ready yet, will try again next time
                return

            rigid_body = observer_frame.getRigidBody()
            if rigid_body is None:
                return

            # Get the frame to compute initial world positions
            frame = rigid_body.getFrame()

            # Transform relative positions to world coordinates for
            # initial setup
            eye_world = frame.transformPointToWorld(
                agx.Vec3(*self.cfg.eye_relative)
            )
            center_world = frame.transformPointToWorld(
                agx.Vec3(*self.cfg.center_relative)
            )
            up_world = frame.transformVectorToWorld(
                agx.Vec3(*self.cfg.up)
            )

            # Create the follower that will update camera position each frame
            self.follower = VirtualCameraSensorRBFollower(
                self.camera,
                eye_world,
                center_world,
                up_world,
                rigid_body
            )

            # Add the follower to the simulation as a step event listener
            # This is required for the follower to receive callbacks
            simulation().add(self.follower)

            self._frame_initialized = True

        except Exception as e:
            # Frame not ready yet, will try again
            print(f"Camera frame following setup failed: {e}")
            pass

    @property
    def data(self) -> np.ndarray:
        """
        Return latest RGB or depth frame from the camera following the bucket
        """
        # Ensure camera is created first
        self._ensure_camera_created()

        # If camera creation failed, return dummy data
        if self.camera is None:
            if self.cfg.depth_camera:
                img = np.zeros((self.cfg.height, self.cfg.width), np.float32)
            else:
                img = np.zeros(
                    (self.cfg.height, self.cfg.width, 3), np.uint8
                )
            self._frame = img
            return self._frame

        # Try to setup frame following if not already done
        self._setup_frame_following()

        img = self.camera.image
        if img.size == 0:
            if self.cfg.depth_camera:
                img = np.zeros((self.cfg.height, self.cfg.width), np.float32)
            else:
                img = np.zeros(
                    (self.cfg.height, self.cfg.width, 3), np.uint8
                )
        self._frame = img
        return self._frame
