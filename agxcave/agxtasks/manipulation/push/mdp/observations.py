# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import torch
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

def joint_angles(env, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    robot  = env.scene.assets[robot_cfg.name]
    angles = robot.get_joint_angles(robot_cfg.joint_names)
    return torch.tensor(angles, device="cpu").unsqueeze(0) 


def joint_velocities(env, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = env.scene.assets[robot_cfg.name]
    vels  = robot.get_joint_speeds(robot_cfg.joint_names)
    return torch.tensor(vels, device="cpu").unsqueeze(0) 


def tool_pos_xz(env, robot_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = env.scene.assets[robot_cfg.name]
    pos   = robot.get_tool_position()
    return torch.tensor([pos.x(), pos.z()], device="cpu").unsqueeze(0) 




def generated_commands(env, command_name: str) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)        # (3,) or (1,3)
    if cmd.dim() == 1:                                          # make sure batch axis exists
        cmd = cmd.unsqueeze(0)                                  # (1,3)
    return cmd.to(env.device)


def tool_minus_cart_xz(env,
                       tool_cfg: SceneEntityCfg,
                       cart_cfg: SceneEntityCfg) -> torch.Tensor:
    """
    Vector (tool.x – cart.x, tool.z – cart.z) in world frame.
    """
    tool_cfg.resolve(env.scene)
    cart_cfg.resolve(env.scene)
    robot = env.scene.assets[tool_cfg.name]
    cart  = env.scene.assets[cart_cfg.name]

    tool_pos = robot.bodies[tool_cfg.body_names[0]].getPosition()
    cart_pos = cart .bodies[cart_cfg.body_names[0]].getPosition()
    return torch.tensor([tool_pos.x() - cart_pos.x(),
                         tool_pos.z() - cart_pos.z()], device="cpu")