from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

try:
    from agxcave.agxenvs.common import ViewerCfg
    from agxcave.agxenvs.ui import Viewer
except Exception:
    pytest.skip("AGX Dynamics bindings are required to import Viewer.", allow_module_level=True)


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
