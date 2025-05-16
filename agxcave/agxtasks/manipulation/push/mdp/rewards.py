import torch
import agxCollide

def robot_push_reward(env,
                      robot_name: str = "robot",
                      tool_name: str = "tool",
                      cart_name: str = "cart",
                      track_name: str = "cart_track") -> torch.Tensor:
    """
    Computes the reward for the robot push task in Isaac Lab style.

    Reward logic:
    - If the robot's tool is in contact with the cart, reward is the cart's angle.
    - If the tool's z-position is below 0.0, reward is -1.
    - Otherwise, reward is 0.

    Args:
        env: The simulation environment.
        robot_name: Name of the robot in the environment.
        tool_name: Name of the robot's tool.
        cart_name: Name of the cart object.
        track_name: Name of the cart's track.

    Returns:
        torch.Tensor: The computed reward.
    """
    # Retrieve objects from the environment
    robot = env.getObject(robot_name)
    tool = env.getObject(tool_name)
    cart = env.getObject(cart_name)
    cart_track = env.getObject(track_name)

    # Get the tool's position
    tool_pos = tool.getTransform().getTranslation()

    # Initialize reward
    reward = 0.0

    # Check for collision between the tool and the cart
    space = env.sim.getSpace()
    matches = agxCollide.GeometryContactPtrVector()
    nb_contacts = space.getGeometryContacts(matches, tool, cart)

    if nb_contacts > 0:
        # If in contact, reward is the cart's angle
        reward = cart_track.getAngle()
    elif tool_pos.z() < 0.0:
        # If tool is below ground level, penalize
        reward = -1.0

    return torch.tensor(reward, device=env.device)
