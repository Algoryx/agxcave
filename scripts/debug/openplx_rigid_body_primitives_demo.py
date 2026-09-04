"""Display minimal OpenPLX cube and sphere rigid-body models."""

from pathlib import Path
from time import perf_counter

import agx
import agxOSG
from agxPythonModules.utils.environment import init_app, root

from agxcave.agxenvs.assets import BoxRigidBodyCfg, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg


OPENPLX_TEST_DATA = Path(__file__).parents[2] / "tests/data/openplx"


def build_scene() -> None:
    """Load the one-body cube and sphere test data on a static floor."""
    start_time = perf_counter()
    floor_cfg = BoxRigidBodyCfg(
        name="floor",
        size=(10.0, 10.0, 0.1),
        material_name="FloorMaterial",
        color=(0.35, 0.35, 0.35),
        motion_control="static",
        init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
    )
    floor_cfg.class_type(floor_cfg)

    assets = (
        ("test_cube", "cube.openplx", "cube", "cube_body", (-1.5, 0.0, 1.0), (0.2, 0.5, 0.9)),
        ("test_sphere", "sphere.openplx", "sphere", "sphere_body", (1.5, 0.0, 1.0), (0.9, 0.4, 0.2)),
        # ("test_cube", "two_bodies.openplx", "two_bodies", "cube_body", (-1.5, 0.0, 1.0), (0.2, 0.5, 0.9)),
    )
    for name, filename, model_name, body_name, position, color in assets:
        cfg = OpenPlxRigidBodyCfg(
            name=name,
            plx_cfg=OpenPLXLoadCfg(
                bundle_name="dummy_bundle",
                model_name=model_name,
                model_path=OPENPLX_TEST_DATA / filename,
            ),
            body_name=body_name,
            material_name="OpenPlxTestMaterial",
            motion_control="dynamics",
            init_state=OpenPlxRigidBodyCfg.InitialStateCfg(pos=position),
        )
        asset = cfg.class_type(cfg)
        visual = agxOSG.createVisual(asset.body, root())
        agxOSG.setDiffuseColor(visual, agx.Vec4f(*color, 1.0))

    print(f"Loaded {len(assets)} OpenPLX test-data bodies in {perf_counter() - start_time:.3f} s.")


def setup_camera(app: agxOSG.ExampleApplication) -> None:
    """Frame the test-data bodies and floor."""
    camera = app.getCameraData()
    camera.eye = agx.Vec3(6.0, -8.0, 5.0)
    camera.center = agx.Vec3(0.0, 0.0, 0.8)
    camera.up = agx.Vec3(0.0, 0.0, 1.0)
    app.applyCameraData(camera)


if __name__ == "__main__":
    init_app(name=__name__, scenes=[(build_scene, "1")], onInitialized=setup_camera, autoStepping=True)
