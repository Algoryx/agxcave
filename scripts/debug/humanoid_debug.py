"""
INTERNAL DEBUG SCRIPT.
Created for testing of Humanoid Torque Control and PD Controller wiring.
"""

import argparse
import logging
import math

from agxPythonModules.utils.environment import simulation, application, root, init_app

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.Humanoid.humanoid_cfg import HumanoidCfg
from agxcave.agxenvs.assets.Humanoid.humanoid import Humanoid
from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainModelCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene import InteractiveScene
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.ui import Viewer
import agxSDK

logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)

def parse_args():
    p = argparse.ArgumentParser(description="Humanoid Joint Controller Sweep")
    p.add_argument(
        "--model", type=str, default="SceneUnitreeH1ToolTorqueControl", help="Humanoid PLX model."
    )
    return p.parse_args()


# A simple debug controller to feed targets to the PD controllers
class StandUpDebugController(agxSDK.StepEventListener):
    def __init__(self, robot: Humanoid):
        super().__init__()
        self.robot = robot
        # The FULL resting pose we want the PD controllers to target
        self.target_pose = {
            'unitreeH1.left_hip_yaw_joint': 0.0,
            'unitreeH1.left_hip_roll_joint': 0.0,
            'unitreeH1.left_hip_pitch_joint': -0.1,
            'unitreeH1.left_knee_joint': 0.3,
            'unitreeH1.left_ankle_joint': -0.2,
            'unitreeH1.right_hip_yaw_joint': 0.0,
            'unitreeH1.right_hip_roll_joint': 0.0,
            'unitreeH1.right_hip_pitch_joint': -0.1,
            'unitreeH1.right_knee_joint': 0.3,
            'unitreeH1.right_ankle_joint': -0.2,
            'unitreeH1.torso_joint': 0.0,
            'unitreeH1.left_shoulder_pitch_joint': 0.0,
            'unitreeH1.left_shoulder_roll_joint': 0.0,
            'unitreeH1.left_shoulder_yaw_joint': 0.0,
            'unitreeH1.left_elbow_joint': 1.2,
            'unitreeH1.right_shoulder_pitch_joint': 0.0,
            'unitreeH1.right_shoulder_roll_joint': 0.0,
            'unitreeH1.right_shoulder_yaw_joint': 0.0,
            'unitreeH1.right_elbow_joint': 1.2,
        }

    def pre(self, t: float):
        # Every physics step, send the position targets to the joint interface.
        # If the IdealPDJointController is working, it will convert these to torques!
        self.robot.joint_interface.set_position_target(self.target_pose)

def build_scene():
    """
    Simple scene with a Humanoid to validate the Torque Control PLX model
    and the IdealPDJointController.
    """
    args = parse_args()

    # Load the Humanoid with the specific Torque Control model
    h1_cfg = HumanoidCfg(
        plx_model_name=args.model
    )

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        viewer = ViewerCfg(
            eye=(3.0, 3.0, 3.0),
            center=(0.0, 0.0, 1.0),
            up=(0.0, 0.0, 1.0),
        )
        robot = h1_cfg
        # Simple flat terrain
        terrain = TerrainModelCfg(
            terrain_material="dirt_1",
            render_heights=False,
            num_elements_x=100,
            num_elements_y=100,
            element_size=0.5,
        )

    # Set the physics engine to run at 500Hz (dt = 0.002) just like Omar's RL environment!
    simulation().setTimeStep(0.002)


    scene = InteractiveScene(SceneCfg(), sim=simulation(), app=application(), root=root())
    _ = Viewer(scene.cfg.viewer)
    scene.reset()

    # Fetch the spawned robot
    robot: Humanoid = scene.get_asset("robot")  # type: ignore

    # Attach our debug PD target sender to the simulation
    debug_controller = StandUpDebugController(robot)
    simulation().add(debug_controller)

    logger.info("Scene built. Robot spawned. Targeting rest pose.")


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)