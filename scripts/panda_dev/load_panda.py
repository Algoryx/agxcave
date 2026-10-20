"""
INTERNAL DEV SCRIPT.
"""

import logging
from typing import cast

import agx
import agxModel
import agxOSG
from agxPythonModules.utils.environment import simulation, application, init_app, root

from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.rigid_body import RigidBody
from agxcave.agxtasks.manipulation.lift.config.franka import FrankaCubeLiftEnvCfg
from agxcave.agxenvs.scene import InteractiveScene


logging.basicConfig(level=logging.INFO, force=True)
logger = logging.getLogger(__name__)

ARM_JOINTS = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)
GRIPPER_OPEN = {
    "panda_finger_joint1": 0.04,
    "panda_finger_joint2": 0.04,
}
GRIPPER_CLOSED = {
    "panda_finger_joint1": 0.0,
    "panda_finger_joint2": 0.0,
}


def build_scene():
    """
    Simple scene with a Franka Panda to make sure it loads.
    """

    sim_ctx = SimulationContext.create_from_agx_env(simulation(), application())
    scene = InteractiveScene(FrankaCubeLiftEnvCfg().scene, sim_ctx=sim_ctx)
    scene.reset()

    panda: Articulation = cast(Articulation, scene.assets["robot"])
    cube: RigidBody = cast(RigidBody, scene.assets["cube"])
    hover_joint_targets = _solve_hover_pose(panda, cube)
    panda.set_joint_positions(hover_joint_targets | GRIPPER_OPEN)
    panda.set_joint_position_target(hover_joint_targets | GRIPPER_OPEN)

    panda.set_joint_position_target(GRIPPER_CLOSED)

    limits = panda.joint_interface.joint_range_limits(ARM_JOINTS)
    high = {j: r[1] for j, r in limits.items()}
    panda.set_joint_position_target(high)

    agxOSG.createAxes(panda.ref_body, agx.AffineMatrix4x4(), root(), 0.2)


def _solve_hover_pose(
    robot: Articulation,
    cube: RigidBody,
    z_offset: float = -0.02,
) -> dict[str, float]:
    hover_rotation = agx.Quat(agx.PI, agx.Vec3(1.0, 0.0, 0.0))
    hover_pose_world = agx.AffineMatrix4x4(
        hover_rotation,
        cube.body.getPosition() + agx.Vec3(0, 0, z_offset),
    )
    hover_pose_base = hover_pose_world * robot.ref_body.getTransform().inverse()
    seed = [robot.joint_interface.position(joint_name) for joint_name in ARM_JOINTS]

    status, joint_positions = robot.kinematic_chains["arm"].agx_chain.computeInverseKinematics(hover_pose_base, seed)
    if status != agxModel.KinematicChain.SUCCESS:
        raise RuntimeError(f"Failed to solve Panda hover IK. Status: {status}")
    agxOSG.createAxes(hover_pose_world, root(), 0.05)
    return dict(zip(ARM_JOINTS, joint_positions, strict=True))


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)
