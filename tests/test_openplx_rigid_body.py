from pathlib import Path

import pytest

agx = pytest.importorskip("agx", reason="AGX Dynamics bindings are required for OpenPLX asset tests.")

from agxcave.agxenvs.assets import OpenPlxRigidBody, OpenPlxRigidBodyCfg  # noqa: E402
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg  # noqa: E402

OPENPLX_TEST_DATA = Path(__file__).parent / "data/openplx"


def test_openplx_rigid_body_cfg_rejects_density_override():
    with pytest.raises(ValueError, match="mass properties are defined by the loaded OpenPLX model"):
        OpenPlxRigidBodyCfg(density=1000.0)


@pytest.mark.parametrize(
    ("filename", "model_name", "body_name", "motion_control"),
    (
        ("cube.openplx", "cube", "cube_body", "kinematics"),
        ("sphere.openplx", "sphere", "sphere_body", "dynamics"),
    ),
)
def test_openplx_rigid_body_loads_one_body_model(application, filename, model_name, body_name, motion_control):
    asset = OpenPlxRigidBody(
        OpenPlxRigidBodyCfg(
            name=f"{body_name}",
            plx_cfg=OpenPLXLoadCfg(
                model_path=OPENPLX_TEST_DATA / filename,
                bundle_name="dummy_bundle",
                model_name=model_name,
            ),
            body_name=body_name,
            material_name="OpenPlxTestMaterial",
            motion_control=motion_control,
        )
    )

    assert asset.body.getName() == f"{body_name}"
    assert isinstance(asset, OpenPlxRigidBody)
    assert len(asset.body.getGeometries()) > 0  # type: ignore
    assert asset.get_material("OpenPlxTestMaterial").getName() == "OpenPlxTestMaterial"
    assert asset.body.getMotionControl() == getattr(agx.RigidBody, motion_control.upper())


def test_openplx_rigid_body_rejects_model_with_multiple_bodies(application):
    cfg = OpenPlxRigidBodyCfg(
        plx_cfg=OpenPLXLoadCfg(
            model_path=OPENPLX_TEST_DATA / "two_bodies.openplx", bundle_name="dummy_bundle", model_name="two_bodies"
        ),
        body_name="cube_body",
        material_name="TestMaterial",
    )

    with pytest.raises(RuntimeError, match="must contain exactly one rigid body; found 2"):
        OpenPlxRigidBody(cfg)


def test_openplx_rigid_body_rejects_model_with_nested_additional_body(application):
    cfg = OpenPlxRigidBodyCfg(
        plx_cfg=OpenPLXLoadCfg(
            model_path=OPENPLX_TEST_DATA / "nested_two_bodies.openplx",
            bundle_name="dummy_bundle",
            model_name="nested_two_bodies",
        ),
        body_name="cube_body",
        material_name="TestMaterial",
    )

    with pytest.raises(RuntimeError, match="must contain exactly one rigid body; found 2"):
        OpenPlxRigidBody(cfg)


def test_openplx_rigid_body_rejects_unknown_body_name(application):
    cfg = OpenPlxRigidBodyCfg(
        plx_cfg=OpenPLXLoadCfg(
            model_path=OPENPLX_TEST_DATA / "cube.openplx",
            bundle_name="dummy_bundle",
            model_name="cube",
        ),
        body_name="unknown_body",
        material_name="TestMaterial",
    )

    with pytest.raises(RuntimeError, match="Rigid body 'cube.unknown_body' was not found"):
        OpenPlxRigidBody(cfg)
