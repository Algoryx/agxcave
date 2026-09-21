"""Open an interactive demo loading OpenPLX rigid bodies from separate files."""

from pathlib import Path
from time import perf_counter

import agx
import agxOSG
from agxPythonModules.utils.environment import init_app

from agxcave.agxenvs.assets import BoxRigidBodyCfg, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg


WARA_ASSETS = Path(__file__).parents[2] / "agxcave/agxenvs/assets/wara_assets"


def build_scene() -> None:
    """Load two one-body OpenPLX files above a simple static floor."""
    start_time = perf_counter()
    floor_cfg = BoxRigidBodyCfg(
        name="floor",
        size=(2.0, 2.0, 0.1),
        material_name="FloorMaterial",
        color=(0.35, 0.35, 0.35),
        motion_control="static",
        init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
    )
    floor_cfg.class_type(floor_cfg)

    assets = (
        ("box_a_001", WARA_ASSETS / "box_a_001/box_a_001.openplx", (-0.35, 0.0, 0.35)),
        ("part_a_004", WARA_ASSETS / "part_a.004/part_a.004.openplx", (0.35, 0.0, 0.35)),
    )
    for name, openplx_file, position in assets:
        cfg = OpenPlxRigidBodyCfg(
            name=name,
            plx_cfg=OpenPLXLoadCfg(
                bundle_name="dummy_bundle",
                model_name=name,
                model_path=openplx_file,
            ),
            body_name=name,
            material_name="WaraDemoMaterial",
            motion_control="dynamics",
            init_state=OpenPlxRigidBodyCfg.InitialStateCfg(pos=position),
        )
        cfg.class_type(cfg)
    print(f"Loaded {len(assets)} OpenPLX rigid bodies in {perf_counter() - start_time:.3f} s.")


def setup_camera(app: agxOSG.ExampleApplication) -> None:
    """Frame the floor and the two loaded bodies."""
    camera = app.getCameraData()
    camera.eye = agx.Vec3(1.8, -2.2, 1.5)
    camera.center = agx.Vec3(0.0, 0.0, 0.15)
    camera.up = agx.Vec3(0.0, 0.0, 1.0)
    app.applyCameraData(camera)


if __name__ == "__main__":
    init = init_app(name=__name__, scenes=[(build_scene, "1")], onInitialized=setup_camera, autoStepping=True)
