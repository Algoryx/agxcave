"""Collision configuration applies to every geometry without enabling authored exclusions."""

import pytest

from agxcave.agxenvs.assets import BoxRigidBodyCfg, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack


def test_primitive_collisions_remain_disabled_through_reset(sim_ctx):
    cfg = BoxRigidBodyCfg(enable_collisions=False)
    with CleanupStack() as cleanup:
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)
        geometry = asset.body.getGeometries()[0]
        assert not geometry.getEnableCollisions()
        asset.reset()
        assert not geometry.getEnableCollisions()


@pytest.mark.parametrize("disable_collisions", [False, True])
def test_imported_collision_flags_cover_all_geometries(sim_ctx, tmp_path, disable_collisions):
    model = tmp_path / "mixed_collisions.openplx"
    model.write_text("""mixed_collisions is Physics3D.System:
    body is Physics3D.Bodies.RigidBody:
        enabled is Physics3D.Geometries.Box:
            size: {0.1, 0.1, 0.1}
        disabled is Physics3D.Geometries.Sphere:
            radius: 0.02
            enable_collisions: false
        inertia.mass: 1
""")
    cfg = OpenPlxRigidBodyCfg(
        plx_cfg=OpenPLXLoadCfg(namespace=None, model_name="mixed_collisions", model_path=model),
        body_name="body",
        material_name="CollisionTest",
    )
    # Exercise the configuration default as well as the explicit disable override.
    if disable_collisions:
        cfg.enable_collisions = False
    with CleanupStack() as cleanup:
        asset = cfg.class_type(cfg)
        cleanup.callback(asset.close)
        geometries = list(asset.body.getGeometries())
        assert len(geometries) == 2
        assert sorted(g.getEnableCollisions() for g in geometries) == (
            [False, False] if disable_collisions else [False, True]
        )
