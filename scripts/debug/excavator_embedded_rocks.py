"""
INTERNAL DEBUG SCRIPT.
Created for testing of excavation using embedded rocks.
"""

import argparse
import logging
from typing import cast

from agxPythonModules.utils.environment import simulation, application, root, init_app

from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    BUCKET_PARTICLE_CFG,
    BUCKET_TERRAIN_CFG,
    KomatsuExcavatorCfg,
    TRACK_TERRAIN_CFG,
)
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import MountansInHorizonCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene import InteractiveScene
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.ui import Viewer

from scripts.excavator_model.gamepad_control import (
    ExcavatorArmGamepadController,
    ExcavatorDriveGamepadController,
    GamepadControl,
)

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Komatsu excavator endpoint sweep")
    p.add_argument("--model", type=str, default="PrismaticVelocityExcavator", help="Excavator model.")
    return p.parse_args()


def build_scene():
    """
    Simple scene with a Komatsu Excavator to validate joint positions, ranges, and motions
    resulting from control commands.
    """

    args = parse_args()

    # load the excavator
    komatsu_cfg = KomatsuExcavatorCfg()
    komatsu_cfg.plx_cfg.model_name = args.model
    if args.model != "PrismaticVelocityExcavator":
        komatsu_cfg.joint_mappings = {}

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        viewer = ViewerCfg(
            eye=(16, 3, 5),
            center=(1, 3, 2),
            up=(0, 0, 1),
        )
        robot = komatsu_cfg
        terrain = DeformableTerrainCfg(heightfield=HeightfieldGeneratorCfg(recipe=MountansInHorizonCfg()))
        bucket_terrain_cm = BUCKET_TERRAIN_CFG
        bucket_particle_cm = BUCKET_PARTICLE_CFG
        track_terrain_cm = TRACK_TERRAIN_CFG

    sim_ctx = SimulationContext.create_from_agx_env(simulation(), application(), root())
    scene = InteractiveScene(SceneCfg(), sim_ctx=sim_ctx)
    _ = Viewer(scene.cfg.viewer)
    scene.reset()

    robot: KomatsuExcavator = cast(KomatsuExcavator, scene.get_asset("robot"))

    slew_hinge_joint = robot.joint_interface.joints["slew_hinge_joint"]
    robot.set_joint_positions({slew_hinge_joint.name: 0.1})
    # robot.cache_body_transforms()
    # robot.reset()

    control = GamepadControl(ExcavatorArmGamepadController(robot), ExcavatorDriveGamepadController(robot))
    control.enable(True)


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)
