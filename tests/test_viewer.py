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
    marker_node = object()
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
                up=agx.Vec3(0.0, 0.0, 1.0),
            ),
            setOrbitCamera=lambda *args: joystick_camera_calls.append(args),
        ),
    )
    viewer._root = cast(osg.Group, object())
    viewer._camera_mode = "orbit"

    viewer._set_orbit_camera()
    viewer.apply_orbit_camera_delta(yaw_delta=0.0, pitch_delta=0.0, zoom_delta=0.0)
    viewer.apply_orbit_camera_delta(yaw_delta=0.1, pitch_delta=0.0, zoom_delta=0.0)

    assert len(orbit_camera_calls) == 1
    assert len(joystick_camera_calls) == 1
    node, eye, center, up = joystick_camera_calls[0]
    assert node is marker_node
    assert tuple(eye) == pytest.approx((-3.0 * math.cos(0.1), -3.0 * math.sin(0.1), 1.0))
    assert tuple(center) == (0.0, 0.0, 0.0)
    assert tuple(up) == pytest.approx((0.0, 0.0, 1.0))


def test_viewer_orbit_camera_clamps_pitch_and_zoom():
    viewer = Viewer.__new__(Viewer)
    calls = []
    viewer._camera_mode = "orbit"
    viewer._orbit_marker_node = object()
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
            setOrbitCamera=lambda *args: calls.append(args),
        ),
    )

    viewer.apply_orbit_camera_delta(yaw_delta=0.0, pitch_delta=10.0, zoom_delta=10.0)

    assert len(calls) == 1
    node, eye, center, up = calls[0]
    limit = math.radians(85.0)
    assert node is viewer._orbit_marker_node
    assert tuple(eye) == pytest.approx((0.0, -0.5 * math.cos(limit), 0.5 * math.sin(limit)))
    assert tuple(center) == (0.0, 0.0, 0.0)
    assert tuple(up) == pytest.approx((0.0, math.sin(limit), math.cos(limit)))


def test_joystick_orbit_continues_from_mouse_adjusted_camera():
    """Use the live pose relative to a moving orbit target, including mouse zoom."""
    viewer = Viewer.__new__(Viewer)
    calls = []
    viewer._camera_mode = "orbit"
    viewer._orbit_marker_node = object()
    viewer._orbit_marker = cast(
        agxCollide.Geometry,
        SimpleNamespace(getPosition=lambda: agx.Vec3(10.0, 0.0, 0.0)),
    )
    live_camera = SimpleNamespace(
        eye=agx.Vec3(8.0, -4.0, 4.0),
        center=agx.Vec3(0.0, 0.0, 0.0),
        up=agx.Vec3(0.0, 0.0, 1.0),
    )
    viewer._app = cast(
        agxOSG.ExampleApplication,
        SimpleNamespace(
            getCameraData=lambda: live_camera,
            setOrbitCamera=lambda *args: calls.append(args),
        ),
    )

    viewer.apply_orbit_camera_delta(yaw_delta=0.1, pitch_delta=0.0, zoom_delta=0.0)

    assert len(calls) == 1
    node, eye, center, up = calls[0]
    assert node is viewer._orbit_marker_node
    assert tuple(eye) == pytest.approx(
        (-2.0 * math.cos(0.1) + 4.0 * math.sin(0.1), -2.0 * math.sin(0.1) - 4.0 * math.cos(0.1), 4.0)
    )
    assert tuple(center) == (0.0, 0.0, 0.0)
    assert tuple(up) == pytest.approx((0.0, 0.0, 1.0))


@pytest.mark.parametrize(
    ("yaw_delta", "pitch_delta", "zoom_delta"),
    [(0.2, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.2), (-0.2, -0.1, 0.2)],
)
def test_joystick_orbit_preserves_mouse_roll(yaw_delta: float, pitch_delta: float, zoom_delta: float):
    """Any joystick camera input must retain roll and the target-relative center."""
    viewer = Viewer.__new__(Viewer)
    calls = []
    viewer._camera_mode = "orbit"
    viewer._orbit_marker_node = object()
    marker_position = agx.Vec3(10.0, 20.0, 1.0)
    center = agx.Vec3(0.25, -0.5, 0.75)
    roll = 0.6
    live_camera = SimpleNamespace(
        eye=marker_position + center + agx.Vec3(0.0, -4.0, 3.0),
        center=center,
        up=agx.Vec3(math.sin(roll), 0.6 * math.cos(roll), 0.8 * math.cos(roll)),
    )
    viewer._orbit_marker = cast(agxCollide.Geometry, SimpleNamespace(getPosition=lambda: marker_position))
    viewer._app = cast(
        agxOSG.ExampleApplication,
        SimpleNamespace(
            getCameraData=lambda: live_camera,
            setOrbitCamera=lambda *args: calls.append(args),
        ),
    )

    viewer.apply_orbit_camera_delta(yaw_delta=yaw_delta, pitch_delta=pitch_delta, zoom_delta=zoom_delta)

    assert len(calls) == 1
    node, eye, actual_center, up = calls[0]
    assert node is viewer._orbit_marker_node
    assert tuple(actual_center) == tuple(center)
    offset = eye - actual_center
    assert offset.length() == pytest.approx(5.0 * math.exp(-zoom_delta))
    assert math.atan2(offset.x(), -offset.y()) == pytest.approx(yaw_delta)
    assert math.atan2(offset.z(), math.hypot(offset.x(), offset.y())) == pytest.approx(
        math.atan2(3.0, 4.0) + pitch_delta
    )
    # Express up in the upright camera basis: its tilt must stay at the
    # mouse-created roll, even while heading/elevation change.
    elevation = math.atan2(3.0, 4.0) + pitch_delta
    right = agx.Vec3(math.cos(yaw_delta), math.sin(yaw_delta), 0.0)
    upright = agx.Vec3(
        -math.sin(elevation) * math.sin(yaw_delta),
        math.sin(elevation) * math.cos(yaw_delta),
        math.cos(elevation),
    )
    expected_up = right * math.sin(roll) + upright * math.cos(roll)
    assert tuple(up) == pytest.approx(tuple(expected_up))
    assert up.length() == pytest.approx(1.0)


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
