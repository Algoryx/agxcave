import torch
import numpy as np
from typing import Sequence, Dict
import agx
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.assets.unitree.unitree import UnitreeH1
from agxcave.agxenvs.mdp import observations as core_mdp_obs


# Note: Consult Algoryx team regarding hardcoded scales for Sim-to-Real transfer

# I am leaving this here just in case. Initially this was the way we got the robot parts, but now we do that in the humanoid.py blueprint. So now it should work by using `SceneEntityCfg = SceneEntityCfg("robot")` instead.
# # --- Helper Math ---
# def _get_body(env: ManagerBasedEnv, suffix: str):
#     """Safely retrieves a rigid body, even if it is hidden inside an OpenPLX Assembly."""
#     # Because our _get_body helper uses .endswith(), we even need to pass the giant "SceneUnitreeH1ToolTorqueControl.unitreeH1.pelvis" string in your humanoid_env_cfg.py file anymore. We can just pass "pelvis" in the config if we want to make it cleaner
    
#     # 1. Check top-level bodies (just in case AGX changes behavior in the future)
#     for rb in env.sim.getRigidBodies():
#         if rb.getName().endswith(suffix):
#             return rb
            
#     # 2. Check inside all assemblies (The OpenPLX V2 Critical Fix)
#     for assembly in env.sim.getAssemblies():
#         for rb in assembly.getRigidBodies():
#             if rb.getName().endswith(suffix):
#                 return rb
                
#     raise ValueError(f"CRITICAL ERROR: RigidBody ending with '{suffix}' not found in simulation or assemblies!")


# these are based on the corresponding functions in h1_env_openplx.py, but rewritten to be general-purpose and use our new helper math function. I need to compare with those if I get any bugs.
# --- Custom Observation Functions ---

# we defined ref_body in humanoid.py
def base_lin_vel(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot")) -> torch.Tensor:
    """Matches Omar's transformVectorToLocal(getVelocity()) using the cached pelvis."""
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body # <--- Directly grabbing the cached pelvis!
    
    local_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())
    return 2.0 * torch.tensor([local_vel.x(), local_vel.y(), local_vel.z()], device=env.device, dtype=torch.float32).unsqueeze(0)

def base_ang_vel(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot")) -> torch.Tensor:
    """Matches Omar's transformVectorToLocal(getAngularVelocity())"""
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body
    
    local_ang_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getAngularVelocity())
    return 0.25 * torch.tensor([local_ang_vel.x(), local_ang_vel.y(), local_ang_vel.z()], device=env.device, dtype=torch.float32).unsqueeze(0)

# this was re-written to avoid using quaternions
def projected_gravity(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot")) -> torch.Tensor:
    """Matches Omar's gravity projection."""
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body
    
    gravity_world = agx.Vec3(0.0, 0.0, -1.0)
    proj_grav = pelvis.getFrame().transformVectorToLocal(gravity_world)
    return torch.tensor([proj_grav.x(), proj_grav.y(), proj_grav.z()], device=env.device, dtype=torch.float32).unsqueeze(0)

# this is from omar's observe function in h1__env_openplx.py. we need the relative joint positions to feed to the neural network, not the absolute ones.
def joint_pos_rel(env: ManagerBasedEnv, joint_names: Sequence[str], ref_p: Dict[str, float], robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot")) -> torch.Tensor:
    """Returns joint positions subtracted by their default rest angles."""
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    positions = robot.joint_interface.positions(joint_names)
    vals = [positions[jname] - ref_p[jname] for jname in joint_names]
    return 1.0 * torch.tensor(vals, device=env.device, dtype=torch.float32).unsqueeze(0)

def gait_phase(env: ManagerBasedEnv) -> torch.Tensor:
    """Returns the sin/cos phase of the gait cycle."""

    cycle_time = getattr(env, 'cycle_time', 0.64)
    step = getattr(env, 'episode_length_buf', 0)
    dt = env.step_dt
    phase = (step * dt) / cycle_time
    
    phase = phase - np.floor(phase) # Numerical stability
    sin_p = np.sin(2 * np.pi * phase)
    cos_p = np.cos(2 * np.pi * phase)
    return torch.tensor([sin_p, cos_p], device=env.device, dtype=torch.float32).unsqueeze(0)

def stance_mask(env: ManagerBasedEnv) -> torch.Tensor:
    """Returns [left_stance, right_stance] using Omar's precise double-support logic."""

    cycle_time = getattr(env, 'cycle_time', 0.64)
    step = getattr(env, 'episode_length_buf', 0)
    dt = env.step_dt
    phase = (step * dt) / cycle_time
    
    phase = phase - np.floor(phase) # Added for numerical stability
    sin_pos = np.sin(2 * np.pi * phase)
    
    left_stance = 1.0 if sin_pos >= -0.1 else 0.0
    right_stance = 1.0 if sin_pos < 0.1 else 0.0
    
    return torch.tensor([left_stance, right_stance], device=env.device, dtype=torch.float32).unsqueeze(0)

# this is a combination of get_feet_contact_forces() and the foot contact logic in observe() in h1_env_openplx
def foot_contact(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg(name="robot")) -> torch.Tensor:
    """Returns exact contact based on >1 Newton force using the cached feet bodies."""
    import agxCollide
    import numpy as np
    
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    sim = env.sim
    
    contact_forces = np.zeros(2)
    contacts = agxCollide.GeometryContactPtrVector()
    
    # We use the explicitly cached bodies from humanoid.py!
    for i, rb in enumerate([robot.left_foot_body, robot.right_foot_body]):
        if rb is None:
            continue
        sim.getSpace().getGeometryContacts(contacts, rb)
        for contact in contacts:
            for point in contact.points():
                force_z = point.getNormalForce().z() + point.getTangentialForce().z()
                geo = contact.geometry(0).getRigidBody()
                if geo and geo.getName() == rb.getName():
                    contact_forces[i] += force_z
                    
    left_contact = 1.0 if contact_forces[0] > 1.0 else 0.0
    right_contact = 1.0 if contact_forces[1] > 1.0 else 0.0
    
    return torch.tensor([left_contact, right_contact], device=env.device, dtype=torch.float32).unsqueeze(0)

# I use this wrapper for this core observations function so that I can use the scale parameter. Otherwise I would need to mess the core function.
def scaled_joint_velocities(env, asset_cfg, joint_names) -> torch.Tensor:
    """Fetches joint velocities from the core framework and applies the Sim-to-Real scale."""
    
    # 1. Get the raw velocities using the untouchable core function
    raw_vel = core_mdp_obs.robot_joint_velocities(env, asset_cfg=asset_cfg, joint_names=joint_names)
    
    # 2. Apply Omar's scale (0.05) and return it
    return raw_vel * 0.05   