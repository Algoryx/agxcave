"""Skybox from directory smoke test.

INTERNAL DEBUG SCRIPT.

Created to sanity-check if the skybox can be loaded from a specific directory.

The placeholder images also show how the skybox axes are oriented in relation to
the world axes.
"""

from pathlib import Path

import agx
import agxOSG
from agxPythonModules.utils.environment import init_app, simulation, root

from agxcave.agxenvs.scene import SceneDecoratorCfg, SkyBoxCfg


def build_scene():
    observer_frame = agx.ObserverFrame()
    simulation().add(observer_frame)
    agxOSG.createVisual(observer_frame, root())

    scene_decorator_cfg = SceneDecoratorCfg(
        sky_box=SkyBoxCfg(
            image_name="placeholder_",
            directory=Path(__file__).parent / "placeholder_skybox",
            file_type=".png",
        ),
    )
    scene_decorator_cfg.class_type(scene_decorator_cfg)


if __name__ == "__main__":
    init = init_app(name=__name__, scenes=[(build_scene, "1")], autoStepping=True)
