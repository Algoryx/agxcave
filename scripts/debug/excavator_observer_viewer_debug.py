"""
INTERNAL DEBUG SCRIPT.
Created for testing observer-based viewer origin on the excavator scene.
"""

from typing import cast

from agxPythonModules.utils.environment import simulation, application, root, init_app

from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    BUCKET_PARTICLE_CFG,
    BUCKET_TERRAIN_CFG,
    KOMATSU_EXCAVATOR_CFG,
    TRACK_TERRAIN_CFG,
    VIEWER_CABIN_CFG,
)
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import MountansInHorizonCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene import InteractiveScene
from agxcave.agxenvs.ui import Viewer

from scripts.excavator_model.gamepad_control import (
    ExcavatorArmGamepadController,
    ExcavatorDriveGamepadController,
    GamepadControl,
)


def build_scene():

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        viewer = VIEWER_CABIN_CFG
        robot = KOMATSU_EXCAVATOR_CFG
        terrain = DeformableTerrainCfg(heightfield=HeightfieldGeneratorCfg(recipe=MountansInHorizonCfg()))
        bucket_terrain_cm = BUCKET_TERRAIN_CFG
        bucket_particle_cm = BUCKET_PARTICLE_CFG
        track_terrain_cm = TRACK_TERRAIN_CFG

    sim_ctx = SimulationContext.create_from_agx_env(simulation(), application(), root())
    scene = InteractiveScene(SceneCfg(), sim_ctx=sim_ctx)
    _ = Viewer(scene.cfg.viewer)
    scene.reset()

    robot: KomatsuExcavator = cast(KomatsuExcavator, scene.get_asset("robot"))
    control = GamepadControl(ExcavatorArmGamepadController(robot), ExcavatorDriveGamepadController(robot))
    control.enable(True)


if __name__ == "__main__":
    _ = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)
