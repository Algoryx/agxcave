"""Native AGX helpers shared by visual-material regression tests."""

from contextlib import contextmanager
from pathlib import Path

import agx
import agxOpenPLX
import agxRender
import agxSDK
import pytest

ASSETS = Path(__file__).resolve().parents[1] / "agxcave/agxenvs/assets"


@contextmanager
def load_asset(relative_path, model):
    init = agx.AutoInit()
    sim = agxSDK.Simulation()
    options = (
        agxOpenPLX.OptParams()
        .withModelName(model)
        .withMapVisuals(True)
        .withBundlePaths((str(ASSETS / "grippers/schunk_EGU_60"), str(ASSETS / "grippers/schunk_EGP_C")))
    )
    result = agxOpenPLX.load_from_file(sim, str(ASSETS / relative_path), options)
    try:
        assert not list(agxOpenPLX.get_error_strings(result.errors()))
        yield result
    finally:
        agxRender.clearScene()
        sim.cleanup()
        del result, init


def materials(result):
    return {
        str(geometry.getName()): shape.getRenderData().getRenderMaterial()
        for geometry in result.toAgxVisualsMapper().getAddedVisualGeometries()
        for shape in geometry.getShapes()
    }


def assert_physics_matches(result, expected_bodies):
    bodies = {str(body.getName()): body for body in result.assembly().get().getRigidBodies()}
    assert set(bodies) == {body["name"] for body in expected_bodies}
    for expected in expected_bodies:
        body = bodies[expected["name"]]
        assert body.getMassProperties().getMass() == pytest.approx(expected["mass"])
        volumes = [shape.getVolume() for geometry in body.getGeometries() for shape in geometry.getShapes()]
        assert volumes == pytest.approx(expected["volumes"])
