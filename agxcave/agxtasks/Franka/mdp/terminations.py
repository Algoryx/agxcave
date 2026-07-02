import torch
from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.assets import Articulation, RigidBody


def object_dropping(
    env: ManagerBasedEnv,
    minimum_height: float = -0.05,
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Terminate the episode if the object falls off the table (below minimum height)."""
    cube: RigidBody = env.scene.assets[object_cfg.name]
    cube_z = cube.body.getPosition().z()

    # True if dropped
    dropped = cube_z < minimum_height
    return torch.tensor([dropped], dtype=torch.bool, device=env.device)


def time_out(env: ManagerBasedEnv, limit: int) -> torch.Tensor:
    is_timeout = env.step_count >= limit - 1
    return torch.tensor([is_timeout], dtype=torch.bool, device=env.device)


def object_lifted(
    env: ManagerBasedEnv,
    maximum_height: float = 0.5,
    object_cfg: SceneEntityCfg = SceneEntityCfg("cube"),
) -> torch.Tensor:
    """Terminate the episode when the object has been lifted to a certain height."""
    cube: RigidBody = env.scene.assets[object_cfg.name]
    cube_z = cube.body.getPosition().z()
    print("Height: ", cube_z)

    # True if dropped
    lifted = cube_z > maximum_height
    return torch.tensor([lifted], dtype=torch.bool, device=env.device)


# FROM THE GENERAL ISAAK LAB MDP TERMINATIONS


def root_height_below_minimum(
    env: ManagerBasedEnv, minimum_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Terminate when the asset's root height is below the minimum height."""
    robot: Articulation = env.scene.assets[asset_cfg.name]

    # Get the z-coordinate of the asset's root position
    # (Using getPosition() assuming it returns an agx.Vec3)
    root_z = robot.ref_body.getPosition().z()

    is_below = root_z < minimum_height
    return torch.tensor([is_below], dtype=torch.bool, device=env.device)
