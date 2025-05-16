import torch

def joint_angles(env, robot_name: str, body_names: list[str]) -> torch.Tensor:
    """Return joint angles for a list of named hinges."""
    robot = env.getObject(robot_name)
    return torch.tensor([robot.hinges[name].getAngle() for name in body_names], device=env.device)


def joint_velocities(env, robot_name: str, body_names: list[str]) -> torch.Tensor:
    """Return joint velocities for a list of named hinges."""
    robot = env.getObject(robot_name)
    return torch.tensor([robot.hinges[name].getCurrentSpeed() for name in body_names], device=env.device)


def tool_pos_xz(env, tool_name: str) -> torch.Tensor:
    pos = env.getObject(tool_name).getPosition()
    return torch.tensor([pos.x(), pos.z()], device=env.device)


def tool_minus_cart_xz(env, tool_name: str, cart_name: str) -> torch.Tensor:
    tool_pos = env.getObject(tool_name).getPosition()
    cart_pos = env.getObject(cart_name).getPosition()
    return torch.tensor([tool_pos.x() - cart_pos.x(), tool_pos.z() - cart_pos.z()], device=env.device)
