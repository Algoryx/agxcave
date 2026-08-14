from pathlib import Path

import pytest

agx = pytest.importorskip("agx", reason="AGX Dynamics bindings are required for OpenPLX asset tests.")

from agxcave.agxenvs.assets import OpenPlxRigidBody, OpenPlxRigidBodyCfg  # noqa: E402


WARA_ASSETS = Path(__file__).parents[1] / "agxcave/agxenvs/assets/wara_assets"


def test_openplx_rigid_body_cfg_rejects_density_override():
    with pytest.raises(ValueError, match="mass properties are defined by the loaded OpenPLX model"):
        OpenPlxRigidBodyCfg(density=1000.0)


@pytest.mark.parametrize(
    ("relative_file", "model_name", "body_name", "motion_control"),
    (
        ("box_a_001/box_a_001.openplx", "box_a_001", "box_a_001", "kinematics"),
        ("part_a.004/part_a.004.openplx", "part_a_004", "part_a_004", "dynamics"),
    ),
)
def test_openplx_rigid_body_loads_separate_wara_model(
    application, relative_file, model_name, body_name, motion_control
):
    asset = OpenPlxRigidBody(
        OpenPlxRigidBodyCfg(
            name=f"{body_name}",
            openplx_file=WARA_ASSETS / relative_file,
            model_name=model_name,
            body_name=body_name,
            material_name="WaraMaterial",
            motion_control=motion_control,
        )
    )

    assert asset.body.getName() == f"{body_name}"
    assert isinstance(asset, OpenPlxRigidBody)
    assert len(asset.body.getGeometries()) > 0  # type: ignore
    assert asset.get_material("WaraMaterial").getName() == "WaraMaterial"
    assert asset.body.getMotionControl() == getattr(agx.RigidBody, motion_control.upper())
