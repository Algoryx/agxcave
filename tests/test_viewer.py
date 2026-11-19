from __future__ import annotations

import math
from types import SimpleNamespace
from typing import cast

import pytest

pytest.importorskip("agx", reason="AGX Dynamics bindings are required to import Viewer.")

import agx
import agxCollide
import agxOSG
import agxSDK
import osg

from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.ui import Viewer


def _viewer_for_origin(origin_type: str, origin_name: str, simulation) -> Viewer:
    viewer = Viewer.__new__(Viewer)
    viewer.cfg = cast(ViewerCfg, SimpleNamespace(origin_type=origin_type, origin_name=origin_name))
    viewer._sim = simulation
    return viewer


def test_viewer_resolves_body_origin_frame():
    frame = object()
    body = SimpleNamespace(getFrame=lambda: frame)
    simulation = SimpleNamespace(getRigidBody=lambda name: body if name == "robot.base" else None)

    viewer = _viewer_for_origin("body", "robot.base", simulation)

    assert viewer._get_origin_frame() is frame


def test_viewer_resolves_observer_origin_frame():
    frame = object()
    observer = SimpleNamespace(getFrame=lambda: frame)
    simulation = SimpleNamespace(getObserverFrame=lambda name: observer if name == "robot.camera" else None)

    viewer = _viewer_for_origin("observer", "robot.camera", simulation)

    assert viewer._get_origin_frame() is frame


def test_viewer_cfg_allows_world_origin_orbit_camera():
    cfg = ViewerCfg(camera_mode="orbit", origin_type="world")

    assert cfg.camera_mode == "orbit"


def test_viewer_orbit_state_preserves_configured_pose_on_first_joystick_update(monkeypatch):
    """The first relative joystick update must start from the configured orbit pose."""
    from agxcave.agxenvs.ui import viewer as viewer_module

    marker = SimpleNamespace(
        setEnableCollisions=lambda _enabled: None,
        setParentFrame=lambda _frame: None,
        getPosition=lambda: agx.Vec3(0.0, 0.0, 0.0),
    )
    marker_node = agxOSG.GeometryNode()
    orbit_camera_calls = []
    joystick_camera_calls = []

    monkeypatch.setattr(viewer_module.agxCollide, "Geometry", lambda _shape: marker)
    monkeypatch.setattr(viewer_module.agxCollide, "Sphere", lambda _radius: object())
    monkeypatch.setattr(viewer_module.agxOSG, "createVisual", lambda _marker, _root: marker_node)
    monkeypatch.setattr(viewer_module.agxOSG, "setAlpha", lambda _node, _alpha: None)
    monkeypatch.setattr(
        viewer_module.agxOSG,
        "setOrbitCamera",
        lambda *args: orbit_camera_calls.append(args),
    )

    viewer = Viewer.__new__(Viewer)
    viewer.cfg = ViewerCfg(
        eye=(-3.0, 0.0, 1.0),
        center=(0.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0),
    )
    viewer._sim = cast(agxSDK.Simulation, SimpleNamespace(add=lambda _marker: None))
    viewer._app = cast(
        agxOSG.ExampleApplication,
        SimpleNamespace(
            getViewer=lambda: object(),
            getCameraData=lambda: SimpleNamespace(
                eye=agx.Vec3(-3.0, 0.0, 1.0),
                center=agx.Vec3(0.0, 0.0, 0.0),
                up=agx.Vec3(1.0, 0.0, 3.0) * (1.0 / math.sqrt(10.0)),
            ),
            applyCameraData=lambda data: joystick_camera_calls.append((data.eye, data.center, data.up)),
        ),
    )
    viewer._root = cast(osg.Group, object())
    viewer._camera_mode = "orbit"

    viewer._set_orbit_camera()
    viewer.apply_orbit_camera_delta(yaw_delta=0.0, pitch_delta=0.0, zoom_delta=0.0)
    viewer.apply_orbit_camera_delta(yaw_delta=0.1, pitch_delta=0.0, zoom_delta=0.0)

    assert len(orbit_camera_calls) == 1
    assert len(joystick_camera_calls) == 1
    eye, center, up = joystick_camera_calls[0]
    assert tuple(eye) == pytest.approx((-3.0 * math.cos(0.1), -3.0 * math.sin(0.1), 1.0))
    assert tuple(center) == (0.0, 0.0, 0.0)
    assert up.length() == pytest.approx(1.0)


def test_viewer_orbit_camera_clamps_pitch_and_zoom():
    viewer = Viewer.__new__(Viewer)
    calls = []
    viewer._camera_mode = "orbit"
    viewer._orbit_marker_node = agxOSG.GeometryNode()
    viewer._last_orbit_submission = None
    viewer._orbit_marker = cast(
        agxCollide.Geometry,
        SimpleNamespace(getPosition=lambda: agx.Vec3(0.0, 0.0, 0.0)),
    )
    viewer._app = cast(
        agxOSG.ExampleApplication,
        SimpleNamespace(
            getCameraData=lambda: SimpleNamespace(
                eye=agx.Vec3(0.0, -1.0, 0.0),
                center=agx.Vec3(0.0, 0.0, 0.0),
                up=agx.Vec3(0.0, 0.0, 1.0),
            ),
            applyCameraData=lambda data: calls.append((data.eye, data.center, data.up)),
        ),
    )

    viewer.apply_orbit_camera_delta(yaw_delta=0.0, pitch_delta=10.0, zoom_delta=10.0)

    assert len(calls) == 1
    eye, center, up = calls[0]
    limit = math.radians(85.0)
    assert tuple(eye) == pytest.approx((0.0, -0.5 * math.cos(limit), 0.5 * math.sin(limit)))
    assert tuple(center) == (0.0, 0.0, 0.0)
    assert tuple(up) == pytest.approx((0.0, math.sin(limit), math.cos(limit)))


def test_joystick_orbit_continues_from_mouse_adjusted_camera():
    """Use the live pose relative to a moving orbit target, including mouse zoom."""
    viewer = Viewer.__new__(Viewer)
    calls = []
    viewer._camera_mode = "orbit"
    viewer._orbit_marker_node = agxOSG.GeometryNode()
    viewer._last_orbit_submission = None
    viewer._orbit_marker = cast(
        agxCollide.Geometry,
        SimpleNamespace(getPosition=lambda: agx.Vec3(10.0, 0.0, 0.0)),
    )
    live_camera = SimpleNamespace(
        eye=agx.Vec3(8.0, -4.0, 4.0),
        center=agx.Vec3(0.0, 0.0, 0.0),
        up=agx.Vec3(2.0, 4.0, 5.0) * (1.0 / math.sqrt(45.0)),
    )
    viewer._app = cast(
        agxOSG.ExampleApplication,
        SimpleNamespace(
            getCameraData=lambda: live_camera,
            applyCameraData=lambda data: calls.append((data.eye, data.center, data.up)),
        ),
    )

    viewer.apply_orbit_camera_delta(yaw_delta=0.1, pitch_delta=0.0, zoom_delta=0.0)

    assert len(calls) == 1
    eye, center, up = calls[0]
    assert tuple(eye) == pytest.approx(
        (-2.0 * math.cos(0.1) + 4.0 * math.sin(0.1), -2.0 * math.sin(0.1) - 4.0 * math.cos(0.1), 4.0)
    )
    assert tuple(center) == (0.0, 0.0, 0.0)
    assert up.length() == pytest.approx(1.0)


def test_joystick_zoom_accumulates_between_renders_and_resyncs_after_mouse_move():
    """A target-relative eye must not be mistaken for a world-space eye."""
    viewer = Viewer.__new__(Viewer)
    viewer._camera_mode = "orbit"
    viewer._orbit_marker_node = agxOSG.GeometryNode()
    viewer._last_orbit_submission = None
    marker_position = agx.Vec3(10.0, 0.0, 0.0)
    viewer._orbit_marker = cast(
        agxCollide.Geometry,
        SimpleNamespace(getPosition=lambda: marker_position),
    )
    camera_state = SimpleNamespace(
        eye=agx.Vec3(10.0, -3.0, 0.0),
        center=agx.Vec3(0.0, 0.0, 0.5),
        up=agx.Vec3(0.0, 0.0, 1.0),
    )
    submitted_eyes = []

    def get_camera_data():
        return SimpleNamespace(
            eye=agx.Vec3(*camera_state.eye),
            center=agx.Vec3(*camera_state.center),
            up=agx.Vec3(*camera_state.up),
        )

    def apply_camera_data(data):
        camera_state.eye = agx.Vec3(*data.eye)
        camera_state.center = agx.Vec3(*data.center)
        # CameraData reads AGX's look-at matrix, which orthogonalizes up.
        view_axis = (data.center - data.eye) * (1.0 / (data.center - data.eye).length())
        projected_up = data.up - view_axis * (data.up * view_axis)
        camera_state.up = projected_up * (1.0 / projected_up.length())
        submitted_eyes.append(tuple(data.eye))

    viewer._app = cast(
        agxOSG.ExampleApplication,
        SimpleNamespace(getCameraData=get_camera_data, applyCameraData=apply_camera_data),
    )

    viewer.apply_orbit_camera_delta(yaw_delta=0.0, pitch_delta=0.0, zoom_delta=0.01)
    viewer.apply_orbit_camera_delta(yaw_delta=0.0, pitch_delta=0.0, zoom_delta=0.01)
    assert submitted_eyes[0] == pytest.approx((0.0, -3.0 * math.exp(-0.01), 0.5))
    assert submitted_eyes[1] == pytest.approx((0.0, -3.0 * math.exp(-0.02), 0.5))

    # A rendered AGX frame puts the tracked eye back in world coordinates.
    camera_state.eye = marker_position + camera_state.eye - camera_state.center
    viewer.apply_orbit_camera_delta(yaw_delta=0.0, pitch_delta=0.0, zoom_delta=0.01)
    assert submitted_eyes[2] == pytest.approx((0.0, -3.0 * math.exp(-0.03), 0.5))

    # Mouse movement changes the live world pose; the next joystick update starts there.
    camera_state.eye = agx.Vec3(8.0, -4.0, 0.0)
    viewer.apply_orbit_camera_delta(yaw_delta=0.0, pitch_delta=0.0, zoom_delta=0.01)
    assert submitted_eyes[3] == pytest.approx((-2.0 * math.exp(-0.01), -4.0 * math.exp(-0.01), 0.5))


@pytest.mark.parametrize(
    ("yaw_delta", "pitch_delta", "zoom_delta"),
    [(0.01, 0.0, 0.0), (0.0, 0.01, 0.0), (0.0, 0.0, 0.01)],
)
def test_joystick_camera_gradually_levels_mouse_roll(yaw_delta: float, pitch_delta: float, zoom_delta: float):
    """Any joystick camera input must ease a mouse-rolled camera upright."""
    viewer = Viewer.__new__(Viewer)
    viewer._camera_mode = "orbit"
    viewer._orbit_marker_node = agxOSG.GeometryNode()
    viewer._last_orbit_submission = None
    viewer._orbit_marker = cast(
        agxCollide.Geometry,
        SimpleNamespace(getPosition=lambda: agx.Vec3(0.0, 0.0, 0.0)),
    )
    live_camera = SimpleNamespace(
        eye=agx.Vec3(0.0, -3.0, 1.0),
        center=agx.Vec3(0.0, 0.0, 0.0),
        up=agx.Vec3(1.0, 0.0, 0.0),
    )
    poses = []

    def apply_camera_data(data):
        eye, center, up = data.eye, data.center, data.up
        poses.append((eye, center, up))
        live_camera.eye = eye
        live_camera.center = center
        live_camera.up = up

    viewer._app = cast(
        agxOSG.ExampleApplication,
        SimpleNamespace(getCameraData=lambda: live_camera, applyCameraData=apply_camera_data),
    )

    for _ in range(60):
        viewer.apply_orbit_camera_delta(
            yaw_delta=yaw_delta, pitch_delta=pitch_delta, zoom_delta=zoom_delta, dt=1.0 / 60.0
        )

    def roll_error(pose):
        eye, center, up = pose
        view_axis = (center - eye) * (1.0 / (center - eye).length())
        level_up = agx.Vec3.Z_AXIS() - view_axis * view_axis.z()
        level_up *= 1.0 / level_up.length()
        return abs(math.atan2(view_axis * up.cross(level_up), up * level_up))

    assert roll_error(poses[0]) > 1.0
    assert roll_error(poses[-1]) < 0.05


def test_joystick_orbit_keeps_the_mouse_manipulator():
    """Repeated joystick camera updates must not replace the mouse manipulator."""
    viewer = Viewer.__new__(Viewer)
    viewer._camera_mode = "orbit"
    viewer._orbit_marker_node = agxOSG.GeometryNode()
    viewer._last_orbit_submission = None
    viewer._orbit_marker = cast(
        agxCollide.Geometry,
        SimpleNamespace(getPosition=lambda: agx.Vec3(0.0, 0.0, 0.0)),
    )
    camera = SimpleNamespace(
        eye=agx.Vec3(0.0, -3.0, 1.0),
        center=agx.Vec3(0.0, 0.0, 0.0),
        up=agx.Vec3(0.0, 1.0, 3.0) * (1.0 / math.sqrt(10.0)),
    )

    class App:
        def __init__(self):
            self.manipulator = object()
            self.replacements = 0
            self.applied = []

        def getCameraData(self):
            return camera

        def getCameraManipulator(self):
            return self.manipulator

        def setOrbitCamera(self, *_args):
            self.manipulator = object()
            self.replacements += 1

        def applyCameraData(self, data):
            self.applied.append(data)

    app = App()
    original_manipulator = app.getCameraManipulator()
    viewer._app = cast(agxOSG.ExampleApplication, app)

    viewer.apply_orbit_camera_delta(yaw_delta=0.1, pitch_delta=0.0, zoom_delta=0.0)
    viewer.apply_orbit_camera_delta(yaw_delta=0.1, pitch_delta=0.0, zoom_delta=0.0)

    assert app.getCameraManipulator() is original_manipulator
    assert app.replacements == 0
    assert len(app.applied) == 2


@pytest.mark.parametrize(
    ("camera_mode", "origin_type", "expected_mode"),
    [
        ("auto", "world", "free"),
        ("auto", "body", "orbit"),
        ("auto", "observer", "orbit"),
        ("free", "body", "free"),
        ("orbit", "world", "orbit"),
        ("orbit", "observer", "orbit"),
    ],
)
def test_viewer_resolves_camera_mode(camera_mode: str, origin_type: str, expected_mode: str):
    viewer = Viewer.__new__(Viewer)
    viewer.cfg = cast(ViewerCfg, SimpleNamespace(camera_mode=camera_mode, origin_type=origin_type))

    assert viewer._resolve_camera_mode() == expected_mode


def test_viewer_exposes_resolved_camera_mode():
    viewer = Viewer.__new__(Viewer)
    viewer._camera_mode = "orbit"

    assert viewer.camera_mode == "orbit"


def _viewer_with_live_camera(eye: agx.Vec3, up: agx.Vec3 | None = None) -> tuple[Viewer, list]:
    viewer = Viewer.__new__(Viewer)
    calls = []
    viewer._camera_mode = "orbit"
    viewer._orbit_marker_node = agxOSG.GeometryNode()
    viewer._last_orbit_submission = None
    viewer._orbit_marker = cast(
        agxCollide.Geometry,
        SimpleNamespace(getPosition=lambda: agx.Vec3(0.0, 0.0, 0.0)),
    )
    viewer._app = cast(
        agxOSG.ExampleApplication,
        SimpleNamespace(
            getCameraData=lambda: SimpleNamespace(
                eye=eye,
                center=agx.Vec3(0.0, 0.0, 0.0),
                up=agx.Vec3(0.0, 0.0, 1.0) if up is None else up,
            ),
            applyCameraData=lambda data: calls.append((data.eye, data.up)),
        ),
    )
    return viewer, calls


@pytest.mark.parametrize(
    ("pitch_delta", "expected_elevation_deg"),
    [(0.0, 89.0), (0.1, 89.0), (-0.01, 89.0 - math.degrees(0.01))],
)
def test_joystick_orbit_does_not_snap_mouse_elevation_beyond_pitch_limit(
    pitch_delta: float, expected_elevation_deg: float
):
    """A mouse pose past the pitch limit is kept unless joystick input moves it back inside."""
    elevation = math.radians(89.0)
    viewer, calls = _viewer_with_live_camera(agx.Vec3(0.0, -3.0 * math.cos(elevation), 3.0 * math.sin(elevation)))

    viewer.apply_orbit_camera_delta(yaw_delta=0.1, pitch_delta=pitch_delta, zoom_delta=0.0)

    assert len(calls) == 1
    eye, _up = calls[0]
    assert math.degrees(math.asin(eye.z() / eye.length())) == pytest.approx(expected_elevation_deg)
    assert eye.length() == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("distance", "zoom_delta", "expected_distance"),
    [
        (150.0, 0.0, 150.0),
        (150.0, -0.1, 150.0),
        (150.0, 0.1, 150.0 * math.exp(-0.1)),
        (0.2, 0.0, 0.2),
        (0.2, 0.1, 0.2),
        (0.2, -0.1, 0.2 * math.exp(0.1)),
    ],
)
def test_joystick_orbit_does_not_snap_mouse_distance_beyond_zoom_limits(
    distance: float, zoom_delta: float, expected_distance: float
):
    """A mouse zoom past the distance limits is kept unless joystick input moves it back inside."""
    viewer, calls = _viewer_with_live_camera(agx.Vec3(0.0, -distance, 0.0))

    viewer.apply_orbit_camera_delta(yaw_delta=0.1, pitch_delta=0.0, zoom_delta=zoom_delta)

    assert len(calls) == 1
    eye, _up = calls[0]
    assert eye.length() == pytest.approx(expected_distance)


@pytest.mark.parametrize("eye_z", [3.0, -3.0])
@pytest.mark.parametrize(
    ("yaw_delta", "pitch_delta", "zoom_delta"),
    [(0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, -0.1, 0.0), (0.0, 0.0, 0.1)],
)
def test_joystick_orbit_handles_exactly_vertical_view(
    eye_z: float, yaw_delta: float, pitch_delta: float, zoom_delta: float
):
    """A mouse pose looking straight up or down must not break joystick input."""
    viewer, calls = _viewer_with_live_camera(agx.Vec3(0.0, 0.0, eye_z), up=agx.Vec3(0.0, 1.0, 0.0))

    viewer.apply_orbit_camera_delta(yaw_delta=yaw_delta, pitch_delta=pitch_delta, zoom_delta=zoom_delta)

    assert len(calls) == 1
    eye, up = calls[0]
    assert all(math.isfinite(value) for value in (*eye, *up))
    assert up.length() == pytest.approx(1.0)
    assert up * eye == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("eye_z", "pitch_delta", "expected_eye"),
    [
        (3.0, -0.1, (0.0, -3.0 * math.sin(0.1), 3.0 * math.cos(0.1))),
        (-3.0, 0.1, (0.0, 3.0 * math.sin(0.1), -3.0 * math.cos(0.1))),
    ],
)
def test_joystick_pitch_leaves_vertical_view_along_screen_up(
    eye_z: float, pitch_delta: float, expected_eye: tuple[float, float, float]
):
    """Pitching away from a vertical view moves the eye along the camera's screen up axis."""
    viewer, calls = _viewer_with_live_camera(agx.Vec3(0.0, 0.0, eye_z), up=agx.Vec3(0.0, 1.0, 0.0))

    viewer.apply_orbit_camera_delta(yaw_delta=0.0, pitch_delta=pitch_delta, zoom_delta=0.0)

    assert len(calls) == 1
    eye, _up = calls[0]
    assert tuple(eye) == pytest.approx(expected_eye, abs=1e-9)
