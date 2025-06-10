# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import torch
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

def joint_velocity_cost(env, robot_cfg: SceneEntityCfg, velocity_limits: tuple[float, ...]) -> torch.Tensor:
    """Penalize joint velocities that exceed the specified limits.
    
    Args:
        env: The simulation environment.
        robot_cfg: Configuration of the robot in the environment.
        velocity_limits: Tuple of maximum allowed velocities for each joint.
    
    Returns:
        torch.Tensor: Cost value (positive when limits are exceeded).
    """
    # Get the robot asset
    robot = env.scene.assets[robot_cfg.name]
    
    # Get current joint velocities
    joint_velocities = []
    for joint_name in robot_cfg.joint_names:
        joint = robot.joints[joint_name]
        joint_velocities.append(joint.get_velocity())
    
    # Convert to tensor
    current_velocities = torch.tensor(joint_velocities, device="cpu")
    velocity_limits_tensor = torch.tensor(velocity_limits, device="cpu")
    
    # Compute cost as sum of squared excess velocities
    excess_velocities = torch.maximum(torch.abs(current_velocities) - velocity_limits_tensor, torch.zeros_like(current_velocities))
    cost = torch.sum(torch.square(excess_velocities))
    
    return cost

def joint_torque_cost(env, robot_cfg: SceneEntityCfg, torque_limits: tuple[float, ...]) -> torch.Tensor:
    """Penalize joint torques that exceed the specified limits.
    
    Args:
        env: The simulation environment.
        robot_cfg: Configuration of the robot in the environment.
        torque_limits: Tuple of maximum allowed torques for each joint.
    
    Returns:
        torch.Tensor: Cost value (positive when limits are exceeded).
    """
    # Get the robot asset
    robot = env.scene.assets[robot_cfg.name]
    
    # Get current joint torques
    joint_torques = []
    for joint_name in robot_cfg.joint_names:
        joint = robot.joints[joint_name]
        joint_torques.append(joint.get_motor_torque())
    
    # Convert to tensor
    current_torques = torch.tensor(joint_torques, device="cpu")
    torque_limits_tensor = torch.tensor(torque_limits, device="cpu")
    
    # Compute cost as sum of squared excess torques
    excess_torques = torch.maximum(torch.abs(current_torques) - torque_limits_tensor, torch.zeros_like(current_torques))
    cost = torch.sum(torch.square(excess_torques))
    
    return cost


def action_cost(env) -> torch.Tensor:
    """Penalize actions using L2 squared kernel.
    
    Args:
        env: The simulation environment.
    
    Returns:
        torch.Tensor: Cost value based on action magnitude.
    """
    # Get the current action from the action manager
    current_action = env.action_manager.action
    
    # Compute cost as sum of squared actions
    cost = torch.sum(torch.square(current_action))
    
    return cost

#def collision_cost(env, robot_cfg: SceneEntityCfg, other_assets_cfg: list[SceneEntityCfg]) -> torch.Tensor:
#    """Penalize collisions between the robot and other specified assets.
#    
#    Args:
#        env: The simulation environment.
#        robot_cfg: Configuration of the robot in the environment.
#        other_assets_cfg: List of configurations for other assets to check collisions with.
#    
#    Returns:
#        torch.Tensor: Cost value (positive when collisions occur).
#    """
#    import agxCollide
#    
#    # Get the robot asset
#    robot = env.scene.assets[robot_cfg.name]
#    
#    # Initialize cost
#    cost = torch.tensor(0.0, device="cpu")
#    
#    # Check collisions with each other asset
#    for other_cfg in other_assets_cfg:
#        other_asset = env.scene.assets[other_cfg.name]
#        
#        # Get collision space
#        space = env.sim.getSpace()
#        matches = agxCollide.GeometryContactPtrVector()
#        
#        # Check collisions between robot and other asset
#        nb_contacts = space.getGeometryContacts(matches, robot.bodies["tool"], other_asset.bodies[other_cfg.name])
#        
#        # Add to cost if there are collisions
#        if nb_contacts > 0:
#            cost += torch.tensor(1.0, device="cpu")
#    
#    return cost 