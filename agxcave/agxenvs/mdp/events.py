# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab
from __future__ import annotations

import random
import logging
from typing import Dict, Tuple, Any, TYPE_CHECKING, cast
from dataclasses import fields
import numpy as np

import agx
import agxOSG
import agxCollide
import agxRender
from agxPythonModules.utils.environment import simulation, root
import agxUtil

from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.assets import MeshObject
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets import RigidBody, RigidBodyCollection
from agxcave.agxenvs.scene.materials.material import TerrainBulkPropertiesCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialParametersCfg,
    ParamDirection,
)
from agxcave.agxenvs.scene.materials.material import set_material_parameters_from_cfg
from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains import DeformableTerrain
from agxcave.agxenvs.sensors import HeightScanner
from agxcave.agxenvs.utils.agx_math import quat_from
from agxcave.agxenvs.mdp.utils import extract_non_none_params

if TYPE_CHECKING:
    from agxcave.agxenvs.manager_based_env import ManagerBasedEnv


logger = logging.getLogger(__name__)

# Debug sphere shown by reset_joints_to_ground_pose(debug_logging=True), replaced on each reset.
_ground_pose_debug_body: agx.RigidBody | None = None


def reset_asset_state_uniform(
    env,
    asset_cfg: SceneEntityCfg,
    position_range: dict[str, tuple[float, float]] | None = None,
    orientation_range: dict[str, tuple[float, float]] | None = None,
    limit_range: dict[str, tuple[float, float]] | None = None,
) -> None:
    """
    Reset the asset's position and orientation by sampling uniformly from given ranges.
    Now integrates with curriculum manager to use curriculum-determined position ranges.

    Args:
        env:
            Your ManagerBasedEnv (contains env.scene.assets).
        asset_cfg:
            A SceneEntityCfg that tells us which asset name (e.g. SceneEntityCfg(name="stone")).
        position_range:
            A dict mapping 'x','y','z' → (min, max).  If a key is missing, that axis is set to 0.0.
            Example:
                {"x": (-10.5, -7.0), "y": (0.5, 0.5), "z": (0.5, 0.5)}
        orientation_range:
            A dict mapping 'roll','pitch','yaw' → (min, max), in radians.  If a key is missing, that angle is 0.0.
            Example:
                {"roll": (0, 0), "pitch": (0, 0), "yaw": (-math.pi, math.pi)}
    """
    # 1) Look up the AGX body for the asset by name
    asset = env.scene.assets[asset_cfg.name]

    # Use the provided position_range directly
    curriculum_position_range = position_range

    # 3) Build a 3‐vector (x, y, z)
    #    If any axis is missing, default to (0.0, 0.0) so it becomes zero displacement.
    pr = curriculum_position_range or {}
    x_min, x_max = pr.get("x", (0.0, 0.0))
    y_min, y_max = pr.get("y", (0.0, 0.0))
    z_min, z_max = pr.get("z", (0.0, 0.0))

    x_val = random.uniform(x_min, x_max)
    y_val = random.uniform(y_min, y_max)
    z_val = random.uniform(z_min, z_max)

    # 4) Build Euler angles (roll, pitch, yaw) - unchanged by curriculum
    orr = orientation_range or {}
    roll_min, roll_max = orr.get("roll", (0.0, 0.0))
    pitch_min, pitch_max = orr.get("pitch", (0.0, 0.0))
    yaw_min, yaw_max = orr.get("yaw", (0.0, 0.0))

    roll_val = random.uniform(roll_min, roll_max)
    pitch_val = random.uniform(pitch_min, pitch_max)
    yaw_val = random.uniform(yaw_min, yaw_max)

    quat = quat_from(roll_val, pitch_val, yaw_val)
    rot = (quat.x(), quat.y(), quat.z(), quat.w())
    if isinstance(asset, (RigidBody, Articulation, MeshObject)):
        asset.set_root_pose(pos=(x_val, y_val, z_val), rot=rot)
        asset.set_root_velocity((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    else:
        raise TypeError(f"Asset '{asset_cfg.name}' does not support root-pose resets: {type(asset)}")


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
    Pick density ∈ density_range, set it on rock's bulk material, then call updateMassProperties().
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


def merge_scene_prop(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg):
    asset = env.scene.assets[asset_cfg.name]
    if isinstance(asset, Articulation):
        asset.create_and_add_merged_body()
    else:
        logger.warning(
            "Trying to merge the scene asset: %s. Which is not Articulation asset. Ignoring",
            asset_cfg.name,
        )


def split_scene_prop(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg):
    asset = env.scene.assets[asset_cfg.name]
    if isinstance(asset, Articulation):
        asset.remove_merged_body()
    else:
        logger.warning(
            "Trying to split the scene asset: %s. Which is not Articulation asset. Ignoring",
            asset_cfg.name,
        )


def reset_joints_from_range(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    position_range: Dict[str, Tuple[float, float]],
) -> None:
    """
    Randomly sample and apply new joint positions for a given asset.

    Parameters
    ----------
    env : ManagerBasedEnv
        The environment whose scene contains the target articulation.
    asset_cfg : SceneEntityCfg
        Configuration identifying which asset in `env.scene.assets` to reset.
    position_range : dict of str → (float, float)
        A mapping from joint name to a `(min_angle, max_angle)` tuple.

    Returns
    -------
    None
    """
    asset = env.scene.assets[asset_cfg.name]
    assert isinstance(asset, Articulation)

    # Sample random joint positions
    joint_pos = {
        joint_name: random.uniform(min_pos, max_pos) for joint_name, (min_pos, max_pos) in position_range.items()
    }

    asset.set_joint_positions(joint_pos)


def reset_joints_to_ground_pose(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    scanner_cfg: SceneEntityCfg,
    chain_name: str,
    distance_range: Tuple[float, float] = (3, 5),
    debug_logging: bool = False,
    height_above_range: Tuple[float, float] = (0.1, 0.4),
    angle_range: Tuple[float, float] = (-np.pi * 0.25, -np.pi * 0.15),
) -> None:
    """
    Set joints so bucket is dig-ready at sampled distance from base

    Parameters
    ----------
    env : ManagerBasedEnv
        The environment whose scene contains the target articulation.
    asset_cfg : SceneEntityCfg
        Configuration identifying which asset in `env.scene.assets` to reset.
    distance_range : (min_distance, max_distance)

    Returns
    -------
    None
    """
    # the vehicle stands with the bucket in the +y direction.
    # camera looks from +x direction
    # scanner2 is connected to observer frame.
    asset = env.scene.assets[asset_cfg.name]
    assert isinstance(asset, Articulation)

    # Get the configured kinematic chain and current angles.
    chain = asset.kinematic_chains[chain_name].agx_chain
    current_angles = [j.asConstraint1DOF().getAngle() for j in chain.getJoints()]

    # Sample a random distance
    distance = random.uniform(*distance_range)

    # Get heights from height-scanner
    sensor = cast(HeightScanner, env.scene.sensors[scanner_cfg.name])

    # Get data from sensor, in world coordinates
    yaw = sensor.yaw_from_xy_projection(sensor.observer_frame)
    x_y_values = sensor.grid_points_world(yaw, sensor.observer_frame.getPosition())
    z_values = sensor.scan_cached_heights(x_y_values)

    # Sample ground point, 'distance' away (measured in sensor 'frame')
    distance_points = np.linspace(0.0, 5.0, x_y_values.shape[0])
    z = np.interp(distance, distance_points, z_values.ravel())
    x = np.interp(distance, distance_points, x_y_values[:, 0])
    y = np.interp(distance, distance_points, x_y_values[:, 1])

    # sample random height above, and angle
    height_above = random.uniform(*height_above_range)
    angle = random.uniform(*angle_range)

    # Point in world coordinates, 20 cm above ground
    p_w = agx.Vec3(x, y, z + height_above)

    if debug_logging:
        # Debug sphere
        global _ground_pose_debug_body
        if _ground_pose_debug_body is not None:
            # After reset/in new simulation _ground_pose_debug_body will already be removed but that's ok
            simulation().remove(_ground_pose_debug_body)

        rb = agx.RigidBody()
        rb.add(agxCollide.Geometry(agxCollide.Sphere(0.1)))
        rb.setPosition(p_w)
        rb.setMotionControl(agx.RigidBody.KINEMATICS)
        agxUtil.setEnableCollisions(rb, False)
        if root() is not None:
            vis = agxOSG.createVisual(rb, root())
            agxOSG.setDiffuseColor(vis, agxRender.Color(0.0, 0.0, 0.0))
        simulation().add(rb)
        _ground_pose_debug_body = rb

    # Get the transform of the undercarriage
    undercarriage = chain.getLinks()[0]
    T_uw = undercarriage.getTransform()

    # Set rotation of the bucket.
    # The bucket rotation is constant in the chassis-frame
    bucket_rotation_b1 = agx.Quat(angle, agx.Vec3(0, 1, 0))

    # We can use the observer_frame of the sensor (which is also attaches to chassis)
    # to transform this to the world frame
    obs_frame_quat = sensor.observer_frame.getRotation()
    bucket_rotation_world = bucket_rotation_b1 * obs_frame_quat  #

    # Build bucket pose, in world coordinates
    bucket_pose_w = agx.AffineMatrix4x4(bucket_rotation_world, p_w)
    # Show axes for debugging
    if debug_logging and root() is not None:
        agxOSG.createAxes(bucket_pose_w, root())

    # Transform pose to undercarriage frame, needed for IK
    # agx.AffineMatrix4x4 have position as last row
    # (and not last column as is common in robotics)
    # and we need to multiply with the matrix from the right.
    bucket_pose_u = bucket_pose_w * T_uw.inverse()
    # Do IK to get list of angles
    status, q = chain.computeInverseKinematics(bucket_pose_u, current_angles)

    # Names of hinges, in same order as a joints
    name_list = [
        "slew_hinge_joint",
        "boom_left_hinge_joint",
        "arm_hinge_joint",
        "bucket_curl_hinge_joint",
        "bucket_left_tilt_prismatic_joint",  # ?? don't know which this should be
        "bucket_rot_hinge_joint",
    ]

    # Construct dict
    joint_pos = {}
    for name, angle in zip(name_list, q):
        # Map angles, as robot.set_joint_position will inverse-map them
        # in the controller.
        joint_pos[name] = asset.joint_interface.joints[name].affine.map_position(angle)

    # Reset some
    joint_pos["slew_hinge_joint"] = 0
    joint_pos["bucket_left_tilt_prismatic_joint"] = 0
    joint_pos["bucket_rot_hinge_joint"] = 0

    # This is probably wrong, as it probably acts on pistons?
    asset.set_joint_positions(joint_pos)


def randomize_terrain_bulk_properties(
    env: ManagerBasedEnv,
    low: TerrainBulkPropertiesCfg,
    high: TerrainBulkPropertiesCfg,
) -> None:

    terrain = cast(DeformableTerrain, env.scene.terrain)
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
            raise ValueError(f"Invalid bounds for '{param_name}': low ({val_low}) > high ({val_high})")

        val = random.uniform(val_low, val_high)
        setattr(new_params, param_name, val)

    set_material_parameters_from_cfg(new_params, bulk_properties)
    logger.info(
        "Finished applying randomized terrain bulk with updated properties: %s",
        extract_non_none_params(new_params),
    )


def randomize_contact_material_parameters(
    env: ManagerBasedEnv,
    low: ContactMaterialParametersCfg,
    high: ContactMaterialParametersCfg,
    cm_cfg: SceneEntityCfg,
) -> None:
    contact_material = env.scene.contact_materials[cm_cfg.name]
    new_params = ContactMaterialParametersCfg()

    def _rand_scalar(lo: float, hi: float) -> float:
        if lo > hi:
            raise ValueError(f"Invalid bounds: {lo} > {hi}")
        return random.uniform(lo, hi)

    def _rand_dir_pair(
        dp_lo: Tuple[float, ParamDirection],
        dp_hi: Tuple[float, ParamDirection],
    ) -> Tuple[float, ParamDirection]:
        lo_val, lo_dir = dp_lo
        hi_val, hi_dir = dp_hi
        if lo_dir is not hi_dir:
            raise ValueError(f"Direction mismatch: {lo_dir} vs {hi_dir}")
        return (_rand_scalar(lo_val, hi_val), lo_dir)

    def _sample_param(lo: Any, hi: Any) -> Any:
        # scalar float
        if isinstance(lo, float):
            return _rand_scalar(lo, hi)

        # single-directional: (float, ParamDirection)
        if isinstance(lo, tuple) and isinstance(lo[1], ParamDirection):
            return _rand_dir_pair(lo, hi)

        # two-directional: ((float,ParamDirection),(float,ParamDirection))
        if isinstance(lo, tuple) and isinstance(lo[0], tuple) and isinstance(lo[0][1], ParamDirection):
            first = _rand_dir_pair(lo[0], hi[0])
            second = _rand_dir_pair(lo[1], hi[1])
            return (first, second)

        # tuple of floats: Tuple[float,float])
        if isinstance(lo, tuple):
            return tuple(_rand_scalar(a, b) for a, b in zip(lo, hi))

        raise TypeError(f"Unsupported parameter type: {type(lo)}")

    # Loop through fields
    for f in fields(low):
        lo = getattr(low, f.name)
        hi = getattr(high, f.name)
        if lo is None or hi is None:
            continue
        new_val = _sample_param(lo, hi)
        setattr(new_params, f.name, new_val)

    contact_material.update_parameters(new_params)
    logger.info(
        "Finished randomizing contact material: %s, new params: %s",
        cm_cfg.name,
        extract_non_none_params(new_params),
    )


def sample_parameter(
    env,
    parameter_name: str = "sampled_parameter",
    parameter_limits: list = [0, 1],
    distribution: str = "uniform",
    separate_values_for_env_instances: bool = True,
) -> None:
    """
    Sample a paramters. Place in env.
    """
    if distribution == "uniform":
        distribution_func = np.random.uniform
    # TODO: Add other distributions
    else:
        raise ValueError(f"Unsupported distribution: {distribution}")

    # Sample
    values = distribution_func(*parameter_limits)

    # Save to environment
    setattr(env, parameter_name, values)


def sample_reach_target_pos(
    env,
    position_range: dict[str, tuple[float, float]] | None = None,
    target_attr: str = "reach_target_pos",
) -> None:
    """
    Sample a random 3-D reaching target and store it as env.<target_attr>.
    Call this at episode reset to generate a new goal each episode.
    """
    pr = position_range or {}
    x = random.uniform(*pr.get("x", (0.0, 0.0)))
    y = random.uniform(*pr.get("y", (4.0, 6.0)))
    z = random.uniform(*pr.get("z", (1.0, 3.0)))
    setattr(env, target_attr, [x, y, z])

    if not hasattr(env.scene, "target_frame") or env.scene.target_frame is None:
        env.scene.target_frame = agx.ObserverFrame("reach_target_frame")
        env.scene.sim.add(env.scene.target_frame)
        if env.scene.root is not None:
            agxOSG.createVisual(env.scene.target_frame, env.scene.root, 0.8)

    transform = agx.AffineMatrix4x4()
    transform.setTranslate(agx.Vec3(x, y, z))
    env.scene.target_frame.setTransform(transform)


def update_terrain_difficulty(
    env: ManagerBasedEnv,
    terrain_cfg: SceneEntityCfg,
) -> None:
    terrain = env.scene.terrain
    if terrain is None:
        raise RuntimeError(f"Terrain {terrain_cfg.name!r} was not found in the scene.")

    heightfield_cfg = terrain.cfg.heightfield
    if isinstance(heightfield_cfg, HeightfieldGeneratorCfg):
        heightfield_cfg.recipe.set_parameter("difficulty", env.difficulty)


def randomize_rigid_body_mass(
    env,
    asset_cfg: SceneEntityCfg,
    mass_range: tuple[float, float],
) -> None:
    """
    Set a random mass on a single RigidBody, or on each body in a RigidBodyCollection.
    """
    asset = env.scene.assets[asset_cfg.name]
    if asset is None:
        raise RuntimeError(f"Asset {asset_cfg.name!r} was not found in the scene.")

    if isinstance(asset, RigidBodyCollection):
        bodies = asset.bodies.values()
    elif isinstance(asset, RigidBody):
        bodies = (asset.body,)
    else:
        raise TypeError(
            f"Asset {asset_cfg.name!r} must be a RigidBody or RigidBodyCollection, got {type(asset).__name__}."
        )

    for body in bodies:
        chosen_mass = random.uniform(mass_range[0], mass_range[1])
        body.getMassProperties().setMass(chosen_mass)
