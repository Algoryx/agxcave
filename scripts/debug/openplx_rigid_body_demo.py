"""Open an interactive demo for separately selectable OpenPLX rigid bodies."""

from pathlib import Path
from time import perf_counter

import agx
import agxOSG
from agxPythonModules.utils.environment import init_app

from agxcave.agxenvs.assets import OpenPLXRigidBodyCfg


WARA_ASSETS = Path(__file__).parents[2] / "agxcave/agxenvs/assets/wara_assets/Parts.openplx"


def build_scene() -> None:
    """Load the Wara floor, box, and part as individual OpenPLX assets."""
    start_time = perf_counter()
    assets = (
        ("floor", "static", (0.0, 0.0, 0.0)),
        ("box_a", "dynamics", (-0.25, 0.0, 0.35)),
        ("part_a_004", "dynamics", (0.25, 0.0, 0.35)),
    )
    for model_name, motion_control, position in assets:
        cfg = OpenPLXRigidBodyCfg(
            name=f"smoke_{model_name}",
            openplx_file=WARA_ASSETS,
            model_name=model_name,
            material_name="WaraSmokeMaterial",
            motion_control=motion_control,
            init_state=OpenPLXRigidBodyCfg.InitialStateCfg(pos=position),
        )
        cfg.class_type(cfg)
    print(f"Loaded {len(assets)} OpenPLX rigid bodies in {perf_counter() - start_time:.3f} s.")


def setup_camera(app: agxOSG.ExampleApplication) -> None:
    """Frame the three loaded Wara assets."""
    camera = app.getCameraData()
    camera.eye = agx.Vec3(1.8, -2.2, 1.5)
    camera.center = agx.Vec3(0.0, 0.0, 0.15)
    camera.up = agx.Vec3(0.0, 0.0, 1.0)
    app.applyCameraData(camera)


if __name__ == "__main__":
    init = init_app(name=__name__, scenes=[(build_scene, "1")], onInitialized=setup_camera, autoStepping=True)
