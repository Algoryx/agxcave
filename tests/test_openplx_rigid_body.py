from pathlib import Path

import pytest

agx = pytest.importorskip("agx", reason="AGX Dynamics bindings are required for OpenPLX asset tests.")

from agxcave.agxenvs.assets import OpenPlxRigidBody, OpenPlxRigidBodyCfg  # noqa: E402


WARA_ASSETS = Path(__file__).parents[1] / "agxcave/agxenvs/assets/wara_assets/Parts.openplx"


@pytest.mark.parametrize(
    ("model_name", "motion_control"),
    (
        ("floor", "static"),
        ("box_a", "kinematics"),
        ("part_a_004", "dynamics"),
    ),
)
def test_openplx_rigid_body_loads_named_wara_model(application, model_name, motion_control):
    asset = OpenPlxRigidBody(
        OpenPlxRigidBodyCfg(
            name=f"smoke_{model_name}",
            openplx_file=WARA_ASSETS,
            body_name=model_name,
            material_name="WaraSmokeMaterial",
            motion_control=motion_control,
        )
    )

    assert asset.body.getName() == f"smoke_{model_name}"
    assert isinstance(asset, OpenPlxRigidBody)
    assert len(asset.body.getGeometries()) > 0  # type: ignore
    assert asset.get_material("WaraSmokeMaterial").getName() == "WaraSmokeMaterial"
    assert asset.body.getMotionControl() == getattr(agx.RigidBody, motion_control.upper())
