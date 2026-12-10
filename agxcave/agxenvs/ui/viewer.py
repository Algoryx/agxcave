"""Configure the camera for an AGX simulation environment.

``Viewer`` sets the camera pose and clipping settings on the AGX
``agxRender``. In orbit mode it configures the renderer's native orbit camera
around a world, body, or observer-frame target.

``ManagerBasedEnv`` creates a Viewer only when the scene has a ``ViewerCfg`` and
``render_interval`` is positive. This includes headless runs that still render
frames; runs with rendering disabled do not create one. The simulation context
owns the AGX application and performs rendering. Viewer owns any frame and
step listener used to follow a moving orbit target.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple, cast

import agx
import agxRender
import agxSDK
from agxPythonModules.agxRender.environment import simulation

from agxcave.agxenvs.utils.deallocatable_step_event_listener import DeallocateableStepEventListener

if TYPE_CHECKING:
    from agxcave.agxenvs.common import ViewerCfg


class _OrbitSubmission(NamedTuple):
    eye: agx.Vec3
    center: agx.Vec3
    up: agx.Vec3
    offset: agx.Vec3


class _TrackedOrbit(DeallocateableStepEventListener):
    """Translate a world-aligned orbit pivot with the selected AGX frame."""

    def __init__(self, origin: agx.Frame, camera: agxRender.CameraData) -> None:
        super().__init__(agxSDK.StepEventListener.LAST_STEP)
        self.origin = origin
        self.pivot = agx.Frame()
        self.center_offset = camera.center - origin.getTranslate()
        self.rendered_pivot = agx.Vec3(*camera.center)

    def last(self, _time: float) -> None:
        self._update_pivot()

    def prepare_render(self) -> None:
        self._update_pivot()
        self.rendered_pivot = self.pivot.getTranslate()

    def _update_pivot(self) -> None:
        self.pivot.setTranslate(self.origin.getTranslate() + self.center_offset)

    def apply_pose(self, camera: agxRender.CameraData) -> None:
        # Preserve any mouse pan relative to the last drawn pivot, even if physics has moved since.
        self.center_offset += camera.center - self.rendered_pivot
        self.rendered_pivot = agx.Vec3(*camera.center)
        self._update_pivot()
        options = agxRender.CameraFollowOptions()
        options.relativePosition = camera.eye - camera.center
        options.relativeLookDirection = camera.center - camera.eye
        options.relativeUp = camera.up
        options.allowUserControl = True
        agxRender.attachCameraTo(self.pivot, options)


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
        self._last_orbit_submission: _OrbitSubmission | None = None
        self._tracked_orbit: _TrackedOrbit | None = None
        self._camera_mode = self._resolve_camera_mode()

        cam = agxRender.getCameraData()
        cam.nearClippingPlane = self.cfg.near_clip
        cam.farClippingPlane = self.cfg.far_clip
        if self.cfg.fov is not None:
            cam.fieldOfView = self.cfg.fov

        origin = None if cfg.origin_type == "world" else self._get_origin_frame()
        eye, center, up = agx.Vec3(*cfg.eye), agx.Vec3(*cfg.center), agx.Vec3(*cfg.up)
        if origin is None:
            cam.eye, cam.center, cam.up = eye, center, up
        else:
            cam.eye = origin.transformPointToWorld(eye)
            cam.center = origin.transformPointToWorld(center)
            cam.up = origin.transformVectorToWorld(up)
        agxRender.applyCameraData(cam)

        if self._camera_mode == "orbit" and origin is not None:
            tracking = _TrackedOrbit(origin, cam)
            self._sim.add(tracking)
            tracking.apply_pose(cam)
            self._tracked_orbit = tracking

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

    def prepare_render(self) -> None:
        """Use the current target position and remember it for subsequent joystick input."""
        if self._tracked_orbit is not None:
            self._tracked_orbit.prepare_render()

    def apply_orbit_camera_delta(
        self, *, yaw_delta: float, pitch_delta: float, zoom_delta: float, dt: float = 1.0 / 60.0
    ) -> None:
        """Apply joystick input to the orbit camera without replacing its mouse manipulator."""
        if self._camera_mode != "orbit":
            raise RuntimeError("Joystick orbit input requires an orbit camera.")

        if yaw_delta == 0.0 and pitch_delta == 0.0 and zoom_delta == 0.0:
            return

        camera = agxRender.getCameraData()
        offset = self._current_orbit_offset(camera)
        rotated_offset, rotated_up = self._rotate_orbit_pose(offset, camera.up, yaw_delta, pitch_delta, zoom_delta)
        up = self._level_orbit_up(rotated_offset, rotated_up, dt)
        self._apply_orbit_pose(camera, rotated_offset, up)

    def _current_orbit_offset(self, camera: agxRender.CameraData) -> agx.Vec3:
        """Continue joystick motion or adopt a camera pose changed by the mouse."""
        last_submission = self._last_orbit_submission
        if last_submission is not None and (
            (camera.eye - last_submission.eye).length() <= 1e-6
            and (camera.center - last_submission.center).length() <= 1e-6
            and (camera.up - last_submission.up).length() <= 1e-6
        ):
            return last_submission.offset
        return camera.eye - camera.center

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

    def _apply_orbit_pose(self, camera: agxRender.CameraData, offset: agx.Vec3, up: agx.Vec3) -> None:
        """Submit an orbit pose and remember AGX's stored camera state."""
        camera.eye = camera.center + offset
        camera.up = up
        agxRender.applyCameraData(camera)
        if self._tracked_orbit is not None:
            self._tracked_orbit.apply_pose(camera)
        applied_camera = agxRender.getCameraData()
        self._last_orbit_submission = _OrbitSubmission(
            agx.Vec3(*applied_camera.eye),
            agx.Vec3(*applied_camera.center),
            agx.Vec3(*applied_camera.up),
            agx.Vec3(*offset),
        )

    def _get_origin_frame(self) -> agx.Frame:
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
        if self._tracked_orbit is not None:
            agxRender.detachCamera()
            self._sim.remove(self._tracked_orbit)
            self._tracked_orbit.close()
            self._tracked_orbit = None
        self._last_orbit_submission = None
