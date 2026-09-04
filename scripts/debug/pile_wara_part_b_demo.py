"""Show a generic pile of Wara ``part_b`` objects falling onto a ground plane."""

from pathlib import Path
from time import perf_counter

import agx
import agxOSG
from agxPythonModules.utils.environment import init_app

from agxcave.agxenvs.assets import BoxRigidBodyCfg, OpenPlxRigidBodyCfg, PileCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.scene import SceneDecoratorCfg


WARA_ASSETS = Path(__file__).parents[2] / "agxcave/agxenvs/assets/wara_assets"


def build_scene() -> None:
    """Create a floor and a bounded pile of independently loaded Wara parts."""
    scene_decorator_cfg = SceneDecoratorCfg(enable_shader_state=True)
    scene_decorator_cfg.class_type(scene_decorator_cfg)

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
    floor_load_time = perf_counter()

    part_b_cfg = OpenPlxRigidBodyCfg(
        name="part_b",
        plx_cfg=OpenPLXLoadCfg(
            bundle_name="WARA",
            model_path=WARA_ASSETS / "part_b/part_b.openplx",
            model_name="part_b",
        ),
        body_name="part_b",
        material_name="LoosePartsMaterial",
        motion_control="dynamics",
    )
    pile_cfg = PileCfg(
        object_cfg=part_b_cfg,
        num_objects=20,
        init_state=PileCfg.InitialStateCfg(pos=(0.0, 0.0, 0.35)),
        sigma_pos=(0.35, 0.35, 0.3),
        sigma_rot=(0.6, 0.6, 3.14),
        position_bounds=((-0.45, 0.45), (-0.45, 0.45), (0.0, 0.6)),
    )
    pile_cfg.class_type(pile_cfg)
    pile_load_time = perf_counter()

    print(
        f"Loaded floor in {floor_load_time - start_time:.3f} s; "
        f"loaded {pile_cfg.num_objects} part_b objects in {pile_load_time - floor_load_time:.3f} s "
        f"({pile_load_time - start_time:.3f} s total)."
    )


def setup_camera(app: agxOSG.ExampleApplication) -> None:
    """Frame the floor and the falling pile."""
    camera = app.getCameraData()
    camera.eye = agx.Vec3(1.6, -1.8, 1.3)
    camera.center = agx.Vec3(0.0, 0.0, 0.25)
    camera.up = agx.Vec3(0.0, 0.0, 1.0)
    app.applyCameraData(camera)


if __name__ == "__main__":
    init_app(name=__name__, scenes=[(build_scene, "1")], onInitialized=setup_camera, autoStepping=True)
