import agx
import torch

# ─────────────────── reward terms ─────────────────── #
# ────────────────────────────── rewards ─────────────────────────────────────
def rock_target_error_x(env,
                        robot_name:  str = "excavator",
                        object_name: str = "rock") -> torch.Tensor:
    # Inverse transform of undercarriage
    T_inv = env.getObject(robot_name).under_carriage_body.getTransform().inverse()
    
    # Rock position in world
    p_rock_w = env.getObject(object_name).getTransform().getTranslation()
    
    # Target position in world
    p_target_w = agx.Vec3(*getattr(env, "target_position"))
    
    # Transform to undercarriage frame
    p_rock_uc = T_inv.transformPoint(p_rock_w)
    p_target_uc = T_inv.transformPoint(p_target_w)
    
    # Return squared error along x-axis
    return torch.tensor(-(p_rock_uc.x() - p_target_uc.x())**2, device=env.device)


def rock_target_error_z(env,
                        robot_name:  str = "excavator",
                        object_name: str = "rock") -> torch.Tensor:
    # Inverse transform of undercarriage
    T_inv = env.getObject(robot_name).under_carriage_body.getTransform().inverse()
    
    # Rock position in world
    p_rock_w = env.getObject(object_name).getTransform().getTranslation()
    
    # Target position in world
    p_target_w = agx.Vec3(*getattr(env, "target_position"))
    
    # Transform to undercarriage frame
    p_rock_uc = T_inv.transformPoint(p_rock_w)
    p_target_uc = T_inv.transformPoint(p_target_w)
    
    # Return squared error along z-axis
    return torch.tensor(-(p_rock_uc.z() - p_target_uc.z())**2, device=env.device)


def chassis_tilt(env,
                 robot_name: str = "excavator") -> torch.Tensor:
    """Chassis roll / pitch / yaw (world → chassis)."""
    eul = env.getObject(robot_name).under_carriage_body.getRotation().getAsEulerAngles() # (3,)     
    return torch.tensor(-(eul[0]**2 + eul[1]**2),
                        device=env.device)             # scalar


def control_energy(env,
                   robot_name:   str = "excavator") -> torch.Tensor:
    if env._current_action is None:
        return torch.zeros(1, device=env.device)
    robot = env.getObject(robot_name)
    forces = torch.tensor([
        robot.arm_prismatics[0].getMotor1D().getCurrentForce(),
        robot.stick_prismatic.getMotor1D().getCurrentForce(),
        robot.bucket_prismatic.getMotor1D().getCurrentForce(),
    ], dtype=torch.float32, device=env.device)
    acts   = torch.tensor(env._current_action,
                          dtype=torch.float32, device=env.device)
    cost   = -(1/3) * (1/2e5)**2 * torch.norm(forces * acts)**2
    return torch.tensor(cost, device=env.device)        # scalar


def success_bonus(env, bonus: float = 5.0) -> torch.Tensor:
    return torch.tensor(float(bonus if env._condition_terminal_condition_2()
                              else 0.0),
                        device=env.device)              # scalar


def dummy_reward_func(env):
    """Dummy reward function that returns a constant reward."""
    return torch.tensor(1.0, device=env.device)