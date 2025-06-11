import torch
import agxCollide
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

def robot_push_reward(env,
                      robot_cfg: SceneEntityCfg,
                      cart_cfg: SceneEntityCfg) -> torch.Tensor:
    """
    Computes the reward for the robot push task in Isaac Lab style.

    Reward logic:
    - If the robot's tool is in contact with the cart, reward is the cart's angle.
    - If the tool's z-position is below 0.0, reward is -1.
    - Otherwise, reward is 0.

    Args:
        env: The simulation environment.
        robot_cf: Config of the robot in the environment.
        cart_name: Config of the cart object.

    Returns:
        torch.Tensor: The computed reward.
    """

    # ------------------------------------------------------------------
    # 1. fetch the real objects
    # ------------------------------------------------------------------
    robot = env.scene.assets[robot_cfg.name]
    cart = env.scene.assets[cart_cfg.name]
    tool_body  = robot.bodies["tool"] # RigidBody
    cart_body   = cart.bodies["cart"] # RigidBody

    # ------------------------------------------------------------------
    # 2. reward logic
    # ------------------------------------------------------------------
    tool_pos = robot.get_tool_position()

    space   = env.sim.getSpace()
    matches = agxCollide.GeometryContactPtrVector()
    nb      = space.getGeometryContacts(matches, tool_body, cart_body)

    reward = 0.0
    if nb > 0:
        reward = cart.get_track_angle()
    elif tool_pos.z() < 0.0:
        reward = -1.0

    return torch.tensor(reward, device="cpu")


import torch
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg


def tool_reach_reward(env,
                      robot_cfg: SceneEntityCfg,
                      command_name: str) -> torch.Tensor:
    """Reward the robot's tool for reaching a target position.

    Computes a reward based on the negative L2 distance between the current
    tool position and the desired target position provided by a command manager.

    Args:
        env: The simulation environment.
        robot_cfg: Scene configuration of the robot.
        command_name: Name of the position command managed by the command manager.

    Returns:
        torch.Tensor: The computed reward (negative distance to encourage minimization).
    """
    # Retrieve the robot asset
    robot = env.scene.assets[robot_cfg.name]

    # Current tool position (world coordinates)
    current_tool_pos = robot.get_tool_position()
    current_tool_pos_tensor = torch.tensor([current_tool_pos.x(), current_tool_pos.y(), current_tool_pos.z()],
                                           device="cpu")

    # Get the commanded target position from the command manager
    target_pos_tensor = env.command_manager.get_command(command_name)

    # Compute the negative distance (L2 norm) as reward
    reward = -torch.norm(current_tool_pos_tensor - target_pos_tensor)

    return reward
