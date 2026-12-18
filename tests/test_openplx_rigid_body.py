from pathlib import Path

import pytest

pytest.importorskip("agx", reason="AGX Dynamics bindings are required for OpenPLX asset tests.")

import agx

from agxcave.agxenvs.assets import OpenPlxRigidBody, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack

OPENPLX_TEST_DATA = Path(__file__).parent / "data/openplx"


@pytest.mark.parametrize(
    ("model_name", "body_name", "expected_registration"),
    [
        ("physical_and_visual", "body", {"physical": True, "disabled_physical": False, "visual": False}),
        ("cube", "cube_body", {"geometry": True}),
    ],
)
def test_openplx_rigid_body_registers_only_collision_enabled_physical_geometries(
    sim_ctx, model_name, body_name, expected_registration
):
    import agxSensor

    asset = OpenPlxRigidBody(
        OpenPlxRigidBodyCfg(
            plx_cfg=OpenPLXLoadCfg(
                model_path=OPENPLX_TEST_DATA / f"{model_name}.openplx",
                namespace=None,
                model_name=model_name,
            ),
            body_name=body_name,
            material_name="OpenPlxTestMaterial",
        )
    )
    try:
        environment = agxSensor.Environment.getOrCreate(sim_ctx.sim)
        assert environment is not None
        asset.add_to_sensor_environment(environment)
        geometries = {geometry.getName().rsplit(".", 1)[-1]: geometry for geometry in asset.body.getGeometries()}
        assert geometries.keys() == expected_registration.keys()
        for name, should_be_registered in expected_registration.items():
            geometry = geometries[name]
            if name == "disabled_physical":
                # Collision participation is independent of the geometry's overall enabled state.
                assert geometry.isEnabled()
                assert not geometry.getEnableCollisions()
            assert environment.remove(geometry) is should_be_registered, geometry.getName()
    finally:
        asset.close()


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
    with CleanupStack() as cleanup:
        asset = OpenPlxRigidBody(
            OpenPlxRigidBodyCfg(
                name=f"{body_name}",
                plx_cfg=OpenPLXLoadCfg(
                    model_path=OPENPLX_TEST_DATA / filename,
                    namespace=None,
                    model_name=model_name,
                ),
                body_name=body_name,
                material_name="OpenPlxTestMaterial",
                motion_control=motion_control,
            )
        )
        cleanup.callback(asset.close)

        assert asset.body.getName() == f"{body_name}"
        assert isinstance(asset, OpenPlxRigidBody)
        assert len(asset.body.getGeometries()) > 0
        assert asset.get_material("OpenPlxTestMaterial").getName() == "OpenPlxTestMaterial"
        assert asset.body.getMotionControl() == getattr(agx.RigidBody, motion_control.upper())


def test_openplx_rigid_body_rejects_model_with_multiple_bodies(application):
    cfg = OpenPlxRigidBodyCfg(
        plx_cfg=OpenPLXLoadCfg(
            model_path=OPENPLX_TEST_DATA / "two_bodies.openplx", namespace=None, model_name="two_bodies"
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
            namespace=None,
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
            namespace=None,
            model_name="cube",
        ),
        body_name="unknown_body",
        material_name="TestMaterial",
    )

    with pytest.raises(RuntimeError, match="Rigid body 'unknown_body' was not found"):
        OpenPlxRigidBody(cfg)
