"""Configure the camera for an AGX simulation environment.

``Viewer`` sets the camera pose and clipping settings on the AGX
``ExampleApplication``. In orbit mode, it creates a small tracked marker so the
mouse and joystick can orbit a world, body, or observer-frame target. AGX's
camera manipulator handles mouse input; Viewer reads its resulting pose when
applying joystick deltas and keeps that manipulator installed.

``ManagerBasedEnv`` creates a Viewer only when the scene has a ``ViewerCfg`` and
``render_interval`` is positive. This includes headless runs that still render
frames; runs with rendering disabled do not create one. The simulation context
owns the AGX application and performs rendering. Viewer configures its camera
and retains the orbit marker for the environment's lifetime.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple, cast

import agx
import agxCollide
import agxOSG
from agxPythonModules.utils.environment import application, root, simulation

if TYPE_CHECKING:
    from agxcave.agxenvs.common import ViewerCfg


class _OrbitSubmission(NamedTuple):
    eye: agx.Vec3
    center: agx.Vec3
    up: agx.Vec3
    offset: agx.Vec3


def _clamp_preserving_current(value: float, current: float, lower: float, upper: float) -> float:
    """Keep an existing mouse pose outside the joystick limits until it moves back inside."""
    return max(min(lower, current), min(max(upper, current), value))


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
        self._last_orbit_submission: _OrbitSubmission | None = None
        self._camera_mode = self._resolve_camera_mode()

        cam = self._app.getCameraData()
        cam.nearClippingPlane = self.cfg.near_clip
        cam.farClippingPlane = self.cfg.far_clip

        if self.cfg.fov is not None:
            cam.fieldOfView = self.cfg.fov

        if self._camera_mode == "free":
            self._set_free_camera_pose(cam)
        self._app.applyCameraData(cam)
        if self._camera_mode == "orbit":
            self._set_orbit_camera()

    @property
    def camera_mode(self) -> str:
        """Resolved camera mode, either "free" or "orbit"."""
        return self._camera_mode

    def _resolve_camera_mode(self) -> str:
        return self.resolve_camera_mode(self.cfg)

    @staticmethod
    def resolve_camera_mode(cfg: ViewerCfg) -> str:
        """Resolve auto mode from configuration before a viewer is created."""
        if cfg.camera_mode != "auto":
            return cfg.camera_mode
        return "free" if cfg.origin_type == "world" else "orbit"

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
        self._last_orbit_submission = None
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

    def apply_orbit_camera_delta(
        self, *, yaw_delta: float, pitch_delta: float, zoom_delta: float, dt: float = 1.0 / 60.0
    ) -> None:
        """Apply joystick input to the orbit camera without replacing its mouse manipulator."""
        if self._camera_mode != "orbit":
            raise RuntimeError("Joystick orbit input requires an orbit camera.")

        if yaw_delta == 0.0 and pitch_delta == 0.0 and zoom_delta == 0.0:
            return

        assert self._orbit_marker_node is not None, "Internal error - uninitialized _orbit_marker_node"
        assert self._orbit_marker is not None, "Internal error - uninitialized _orbit_marker"
        camera = self._app.getCameraData()
        offset = self._current_orbit_offset(camera)
        rotated_offset, rotated_up = self._rotate_orbit_pose(offset, camera.up, yaw_delta, pitch_delta, zoom_delta)
        up = self._level_orbit_up(rotated_offset, rotated_up, dt)
        self._apply_orbit_pose(camera, rotated_offset, up)

    def _current_orbit_offset(self, camera: agxOSG.CameraData) -> agx.Vec3:
        """Continue joystick motion or adopt a camera pose changed by the mouse."""
        last_submission = self._last_orbit_submission
        if last_submission is not None and (
            (camera.eye - last_submission.eye).length() <= 1e-6
            and (camera.center - last_submission.center).length() <= 1e-6
            and (camera.up - last_submission.up).length() <= 1e-6
        ):
            # Before the next render, AGX returns the target-relative eye that
            # applyCameraData wrote into the camera matrix. Continue from our
            # previous target-relative offset instead of subtracting the marker again.
            return last_submission.offset

        # After rendering, the eye is in world coordinates relative to
        # the tracked marker. CameraData.center is the manipulator's local
        # center, used when submitting the target-relative eye below.
        assert self._orbit_marker is not None, "Internal error - uninitialized _orbit_marker"
        return camera.eye - self._orbit_marker.getPosition()

    @staticmethod
    def _rotate_orbit_pose(
        offset: agx.Vec3, up: agx.Vec3, yaw_delta: float, pitch_delta: float, zoom_delta: float
    ) -> tuple[agx.Vec3, agx.Vec3]:
        """Rotate and zoom the tracked eye while retaining out-of-range mouse poses."""
        horizontal_distance = math.hypot(offset.x(), offset.y())
        current_distance = offset.length()
        if horizontal_distance > 1e-6 * current_distance:
            heading_x, heading_y = offset.x(), offset.y()
        else:
            # A vertical view has no horizontal offset; the eye sits opposite
            # the screen-up direction when looking down, and along it when up.
            side = -1.0 if offset.z() > 0.0 else 1.0
            heading_x, heading_y = side * up.x(), side * up.y()
        # The AGX orbit camera measures heading from negative Y toward positive X.
        heading = math.atan2(heading_x, -heading_y) + yaw_delta
        current_elevation = math.atan2(offset.z(), horizontal_distance)
        # Clamp joystick input to the limits, but widen them to the current
        # pose so a mouse pose outside the limits is not snapped back.
        elevation_limit = math.radians(85.0)
        elevation = _clamp_preserving_current(
            current_elevation + pitch_delta, current_elevation, -elevation_limit, elevation_limit
        )
        distance = _clamp_preserving_current(current_distance * math.exp(-zoom_delta), current_distance, 0.5, 100.0)
        yaw_rotation = agx.Quat(yaw_delta, agx.Vec3.Z_AXIS())
        pitch_rotation = agx.Quat(
            current_elevation - elevation,
            agx.Vec3(math.cos(heading), math.sin(heading), 0.0),
        )
        rotated_offset = pitch_rotation * (yaw_rotation * offset)
        rotated_offset *= distance / current_distance
        rotated_up = pitch_rotation * (yaw_rotation * up)
        return rotated_offset, rotated_up

    @staticmethod
    def _level_orbit_up(offset: agx.Vec3, up: agx.Vec3, dt: float) -> agx.Vec3:
        """Ease mouse-created camera roll toward upright during joystick input."""
        # Keep the mouse's roll on the first joystick frame, then ease toward
        # an upright view for as long as joystick camera input is active.
        view_axis = offset * (-1.0 / offset.length())
        level_up = agx.Vec3.Z_AXIS() - view_axis * view_axis.z()
        if level_up.length() > 1e-6:
            level_up *= 1.0 / level_up.length()
            roll = math.atan2(view_axis * up.cross(level_up), up * level_up)
            roll_step = roll * (1.0 - math.exp(-4.0 * dt))
            return agx.Quat(roll_step, view_axis) * up
        # Every up vector is level when looking straight up or down.
        return up

    def _apply_orbit_pose(self, camera: agxOSG.CameraData, offset: agx.Vec3, up: agx.Vec3) -> None:
        """Submit a target-relative pose and remember AGX's stored camera state."""
        # Updating CameraData retains the node-tracking mouse manipulator;
        # setOrbitCamera would replace it on every joystick frame.
        camera.eye = camera.center + offset
        camera.up = up
        self._app.applyCameraData(camera)
        # AGX can orthogonalize the submitted up vector in its view matrix.
        # Compare future reads against the pose AGX actually stored.
        applied_camera = self._app.getCameraData()
        self._last_orbit_submission = _OrbitSubmission(
            agx.Vec3(*applied_camera.eye),
            agx.Vec3(*applied_camera.center),
            agx.Vec3(*applied_camera.up),
            agx.Vec3(*offset),
        )

    def _get_origin_frame(self):
        if self.cfg.origin_type == "body":
            body = self._sim.getRigidBody(cast(str, self.cfg.origin_name))
            if body is None:
                raise RuntimeError(f"Rigid body '{self.cfg.origin_name}' not found in simulation.")
            return body.getFrame()

        if self.cfg.origin_type == "observer":
            observer = self._sim.getObserverFrame(cast(str, self.cfg.origin_name))
            if observer is None:
                raise RuntimeError(f"Observer frame '{self.cfg.origin_name}' not found in simulation.")
            return observer.getFrame()

        raise ValueError(f"Unknown origin_type {self.cfg.origin_type}")

    def close(self) -> None:
        self._last_orbit_submission = None
        self._orbit_marker = None
        self._orbit_marker_node = None
