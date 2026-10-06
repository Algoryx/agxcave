"""Skybox smoke test.

INTERNAL DEBUG SCRIPT.

Created to sanity-check if the skybox can be loaded correctly behind objects.
"""

from agxPythonModules.utils.environment import init_app

from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
from agxcave.agxenvs.scene import SceneDecoratorCfg, SkyBoxCfg


def build_scene():
    box_cfg = BoxRigidBodyCfg(
        name="box",
        size=(0.5, 0.5, 0.5),
        motion_control="static",
    )
    box_cfg.class_type(box_cfg)

    scene_decorator_cfg = SceneDecoratorCfg(
        sky_box=SkyBoxCfg(
            image_name="skyboxes/citrus_orchard_",
            file_type=".dds",
        ),
    )
    scene_decorator_cfg.class_type(scene_decorator_cfg)


if __name__ == "__main__":
    init = init_app(name=__name__, scenes=[(build_scene, "1")], autoStepping=True)
