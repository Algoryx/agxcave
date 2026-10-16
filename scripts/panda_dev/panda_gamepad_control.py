"""
INTERNAL DEV SCRIPT.
Use this to validate direct gamepad control of the Franka Panda joints.
"""

import logging
from typing import cast

from agxPythonModules.utils.environment import application, init_app, simulation

from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxtasks.manipulation.lift.config.franka import FrankaCubeLiftEnvCfg
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.scene import InteractiveScene

from scripts.excavator_model.joint_overlay import JointOverlay
from scripts.panda_dev.gamepad_control import PandaGamepadController


logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)


def build_scene():

    sim_ctx = SimulationContext.create_from_agx_env(simulation(), application())
    scene = InteractiveScene(FrankaCubeLiftEnvCfg().scene, sim_ctx=sim_ctx)
    scene.reset()

    robot: Articulation = cast(Articulation, scene.get_asset("robot"))

    control = PandaGamepadController(robot)
    control.activate()

    ji = robot.joint_interface

    overlay = JointOverlay()
    overlay.add_header("Gamepad rate cmd")
    for joint_name in control.last_cmd:
        overlay.add_line(joint_name, lambda joint_name=joint_name: control.last_cmd[joint_name])

    overlay.add_blank()
    overlay.add_header("Joint positions")
    for joint_name in control.last_cmd:
        overlay.add_line(joint_name, lambda joint_name=joint_name: ji.position(joint_name))

    overlay.add_blank()
    overlay.add_header("Target positions")
    for joint_name in control.target_positions:
        overlay.add_line(
            joint_name,
            lambda joint_name=joint_name: control.target_positions[joint_name],
        )


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)
