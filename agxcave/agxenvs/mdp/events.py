# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import random
import logging
from typing import Dict, Tuple
from dataclasses import fields

import agx

from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.assets import MeshObject
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.scene.materials.material import TerrainBulkPropertiesCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactMaterialParametersCfg
from agxcave.agxenvs.scene.materials.material import set_material_parameters_from_cfg


logger = logging.getLogger(__name__)


def reset_asset_state_uniform(
    env,
    asset_cfg: SceneEntityCfg,
    position_range: dict[str, tuple[float, float]] = None,
    orientation_range: dict[str, tuple[float, float]] = None,
) -> None:
    """
    Reset the rock’s position and orientation by sampling uniformly from given ranges.
    No velocity is applied (we zero out any existing velocity).

    Args:
        env:
            Your ManagerBasedEnv (contains env.scene.assets).
        asset_cfg:
            A SceneEntityCfg that tells us which asset name is “rock” (e.g. SceneEntityCfg(name="rock")).
        position_range:
            A dict mapping 'x','y','z' → (min, max).  If a key is missing, that axis is set to 0.0.
            Example:
                {"x": (-10.5, -7.0), "y": (0.5, 0.5), "z": (0.5, 0.5)}
        orientation_range:
            A dict mapping 'roll','pitch','yaw' → (min, max), in radians.  If a key is missing, that angle is 0.0.
            Example:
                {"roll": (0, 0), "pitch": (0, 0), "yaw": (-math.pi, math.pi)}
    """
    # 1) Look up the AGX body for the rock by name
    asset = env.scene.assets[asset_cfg.name]

    # 2) Build a 3‐vector (x, y, z)
    #    If any axis is missing, default to (0.0, 0.0) so it becomes zero displacement.
    pr = position_range or {}
    x_min, x_max = pr.get("x", (0.0, 0.0))
    y_min, y_max = pr.get("y", (0.0, 0.0))
    z_min, z_max = pr.get("z", (0.0, 0.0))

    x_val = random.uniform(x_min, x_max)
    y_val = random.uniform(y_min, y_max)
    z_val = random.uniform(z_min, z_max)

    # 3) Build Euler angles (roll, pitch, yaw)
    orr = orientation_range or {}
    roll_min, roll_max = orr.get("roll", (0.0, 0.0))
    pitch_min, pitch_max = orr.get("pitch", (0.0, 0.0))
    yaw_min, yaw_max = orr.get("yaw", (0.0, 0.0))

    roll_val = random.uniform(roll_min, roll_max)
    pitch_val = random.uniform(pitch_min, pitch_max)
    yaw_val = random.uniform(yaw_min, yaw_max)

    asset.set_pose(x_val, y_val, z_val, roll_val, pitch_val, yaw_val)


def randomize_asset_geometry(
    env,
    asset_cfg: SceneEntityCfg,
    asset_mesh_paths: list[str],
    scale_range: tuple[float, float] = (0.001, 0.002),
) -> None:
    """
    Look up the MeshObject by name, then pick one mesh and a random uniform
    scale in [scale_range[0], scale_range[1]]. All AGX calls are hidden inside MeshObject.
    """
    asset: MeshObject = env.scene.assets[asset_cfg.name]
    asset.randomize_geometry(asset_mesh_paths, scale_range=scale_range)


def randomize_rock_density(
    env,
    rock_cfg: SceneEntityCfg,
    density_range: tuple[float, float] = (1500.0, 3000.0),
) -> None:
    """
    Pick density ∈ density_range, set it on rock’s bulk material, then call updateMassProperties().
    """
    rock = env.scene.assets[rock_cfg.name]
    chosen_density = random.uniform(density_range[0], density_range[1])

    geom = rock.getGeometries()[0]
    mat = geom.getMaterial().getBulkMaterial()
    mat.setDensity(chosen_density)
    rock.updateMassProperties()


def randomize_excavator_configuration(
    env,
    excavator_cfg: SceneEntityCfg,
) -> None:
    """
    Compute a new excavator placement based on the current rock CM, then set it.
    Assumes env._generate_excavator_configuration(rock_cm: agx.Vec3) → (x, y, z).
    """
    # Look up both rock and excavator
    rock = env.scene.assets[excavator_cfg.rock_cfg.name]  # or pass rock_cfg separately
    excavator = env.scene.assets[excavator_cfg.name]

    # 1) Get rock’s CM position
    rock_cm = rock.getCmPosition()

    # 2) Ask env to generate (x,y,z) for excavator
    new_xyz = env._generate_excavator_configuration(rock_cm)
    pos = agx.Vec3(new_xyz[0], new_xyz[1], new_xyz[2])
    excavator.setCmPosition(pos)
    excavator.setVelocity(agx.Vec3(0, 0, 0))


def reset_joints_from_range(
    env: ManagerBasedEnv,
    position_range: Dict[str, Tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """
    Randomly sample and apply new joint positions for a given asset.

    For each entry in `position_range`, this picks a value uniformly between
    `min_value` and `max_value` and sets it on the specified robot articulation.

    Parameters
    ----------
    env : ManagerBasedEnv
        The environment whose scene contains the target articulation.
    position_range : dict of str → (float, float)
        A mapping from joint name to a `(min_angle, max_angle)` tuple; each joint
        will be assigned a random position in that inclusive range.
    asset_cfg : SceneEntityCfg, optional
        Configuration identifying which asset in `env.scene.assets` to reset.
        Defaults to `SceneEntityCfg("robot")`.

    Returns
    -------
    None

    Raises
    ------
    KeyError
        If `asset_cfg.name` is not found in `env.scene.assets`.
    """
    asset: Articulation = env.scene.assets[asset_cfg.name]
    joint_pos = {jn: random.uniform(*pr) for jn, pr in position_range.items()}
    asset.set_joint_positions(joint_pos)


def randomize_terrain_bulk_properties(
    env: ManagerBasedEnv,
    low: TerrainBulkPropertiesCfg,
    high: TerrainBulkPropertiesCfg,
) -> None:

    terrain = env.scene.terrain
    assert terrain
    terrain_material = terrain.terrain.getTerrainMaterial()
    bulk_properties = terrain_material.getBulkProperties()

    new_params = TerrainBulkPropertiesCfg()

    for field in fields(low):
        param_name = field.name
        val_low = getattr(low, param_name)
        val_high = getattr(high, param_name)

        if val_low is None or val_high is None:
            continue

        if val_low > val_high:
            raise ValueError(
                f"Invalid bounds for '{param_name}': low ({val_low}) > high ({val_high})"
            )

        val = random.uniform(val_low, val_high)
        setattr(new_params, param_name, val)

    set_material_parameters_from_cfg(new_params, bulk_properties)
    logger.info(
        "Finished applying randomized terrain bulk with updated properties: %s",
        {
            f.name: getattr(new_params, f.name)
            for f in fields(new_params)
            if getattr(new_params, f.name) is not None
        },
    )


def randomize_contact_material_parameters(
    env: ManagerBasedEnv, low: ContactMaterialParametersCfg, high: ContactMaterialParametersCfg
) -> None:
    pass
