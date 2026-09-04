"""Benchmark and display cloned OpenPLX rigid bodies."""

from pathlib import Path
from time import perf_counter

import agx
import agxOSG
import numpy as np
from agxPythonModules.utils.environment import init_app, root, simulation

from agxcave.agxenvs.assets import BoxRigidBodyCfg, OpenPlxRigidBodyCfg
from agxcave.agxenvs.assets.openplx_load_cfg import OpenPLXLoadCfg
from agxcave.agxenvs.scene import SceneDecoratorCfg
from agxcave.agxenvs.utils.agx_math import quat_from


WARA_ASSETS = Path(__file__).parents[2] / "agxcave/agxenvs/assets/wara_assets"
NUM_PARTS = 20


def sample_transform() -> agx.AffineMatrix4x4:
    position = agx.Vec3(*np.random.normal((0.0, 0.0, 0.4), (0.35, 0.35, 0.25)))
    rotation = quat_from(*np.random.normal(0.0, (0.6, 0.6, 3.14)))
    return agx.AffineMatrix4x4(rotation, position)


def build_scene() -> None:
    """Load one Wara part and clone it instead of loading the file repeatedly."""
    scene_decorator_cfg = SceneDecoratorCfg(enable_shader_state=True)
    scene_decorator_cfg.class_type(scene_decorator_cfg)

    floor_cfg = BoxRigidBodyCfg(
        name="floor",
        size=(2.0, 2.0, 0.1),
        material_name="FloorMaterial",
        color=(0.35, 0.35, 0.35),
        motion_control="static",
        init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
    )
    floor_cfg.class_type(floor_cfg)

    start_time = perf_counter()
    source_cfg = OpenPlxRigidBodyCfg(
        name="part_b_000",
        plx_cfg=OpenPLXLoadCfg(
            bundle_name="WARA",
            model_path=WARA_ASSETS / "part_b/part_b.openplx",
            model_name="part_b",
        ),
        body_name="part_b",
        material_name="LoosePartsMaterial",
        motion_control="dynamics",
    )
    source = source_cfg.class_type(source_cfg)
    source.body.setTransform(sample_transform())
    source_geometries = list(source.body.getGeometries())
    visual_indices = [
        index for index, geometry in enumerate(source_geometries) if len(agxOSG.findGeometryNodes(geometry, root())) > 0
    ]
    if not visual_indices:
        raise RuntimeError("The OpenPLX body has no geometries with an existing OSG visual node.")
    load_time = perf_counter()

    for index in range(1, NUM_PARTS):
        body = source.body.clone(True)
        body.setName(f"part_b_{index:03d}")
        body.setTransform(sample_transform())
        simulation().add(body)
        cloned_geometries = list(body.getGeometries())
        for visual_index in visual_indices:
            agxOSG.createVisual(cloned_geometries[visual_index], root())
    clone_time = perf_counter()

    print(
        f"Loaded one OpenPLX part with {len(visual_indices)} visual geometries in {load_time - start_time:.3f} s; "
        f"cloned {NUM_PARTS - 1} bodies in {clone_time - load_time:.3f} s "
        f"({clone_time - start_time:.3f} s total)."
    )


def setup_camera(app: agxOSG.ExampleApplication) -> None:
    camera = app.getCameraData()
    camera.eye = agx.Vec3(1.6, -1.8, 1.3)
    camera.center = agx.Vec3(0.0, 0.0, 0.25)
    camera.up = agx.Vec3(0.0, 0.0, 1.0)
    app.applyCameraData(camera)


if __name__ == "__main__":
    init_app(name=__name__, scenes=[(build_scene, "1")], onInitialized=setup_camera, autoStepping=True)
