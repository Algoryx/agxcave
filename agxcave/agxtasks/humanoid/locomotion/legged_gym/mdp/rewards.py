import torch
import numpy as np
import agx
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.assets.unitree.unitree import UnitreeH1
import agxcave.agxtasks.humanoid.locomotion.legged_gym.mdp.observations as obs
from agxcave.agxtasks.humanoid.locomotion.legged_gym.mdp import contact_utils

from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from typing import Sequence


# ---------------------------------------------------------
# 1. LINEAR VELOCITY TRACKING
# ---------------------------------------------------------
def tracking_lin_vel_x(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
    sigma: float = 0.25,
) -> torch.Tensor:
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body

    local_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())
    vx = torch.tensor(local_vel.x(), device=env.device, dtype=torch.float32)

    command = env.command_manager.get_command(command_name)
    target_vx = command[0]

    error = torch.square(target_vx - vx)
    return torch.exp(-error / sigma)


def tracking_lin_vel_x_high_speed(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
    x_sigma: float = 0.25,
    y_gate_sigma: float = 0.10,
    min_speed: float = 1.0,
    max_speed: float = 2.0,
) -> torch.Tensor:
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body

    local_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())
    local_vel_x = torch.tensor(local_vel.x(), device=env.device, dtype=torch.float32)
    local_vel_y = torch.tensor(local_vel.y(), device=env.device, dtype=torch.float32)

    command = env.command_manager.get_command(command_name)
    target_vx = command[0]
    target_vy = command[1]

    speed_scale = torch.clamp((target_vx - min_speed) / (max_speed - min_speed), 0.0, 1.0)

    x_error = torch.square(target_vx - local_vel_x)
    y_error = torch.square(target_vy - local_vel_y)

    return speed_scale * torch.exp(-x_error / x_sigma) * torch.exp(-y_error / y_gate_sigma)


def tracking_lin_vel_y(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
    sigma: float = 0.05,
) -> torch.Tensor:
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body

    local_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())
    vy = torch.tensor(local_vel.y(), device=env.device, dtype=torch.float32)

    command = env.command_manager.get_command(command_name)
    target_vy = command[1]

    error = torch.square(target_vy - vy)
    return torch.exp(-error / sigma)


# ---------------------------------------------------------
# 2. ANGULAR VELOCITY TRACKING (YAW)
# ---------------------------------------------------------
def tracking_ang_vel(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), 
    command_name: str = "base_velocity", 
    sigma: float = 0.25
) -> torch.Tensor:
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body
    
    pelvis_ang_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getAngularVelocity())
    torso = next((rb for rb in robot._bodies if rb.getName().endswith("torso_link")), pelvis)
    torso_ang_vel = torso.getFrame().transformVectorToLocal(torso.getAngularVelocity())
    
    target_yaw_vel = env.command_manager.get_command(command_name)[2]
    
    pelvis_error = torch.square(target_yaw_vel - pelvis_ang_vel.z())
    torso_error = torch.square(target_yaw_vel - torso_ang_vel.z())
    
    return torch.exp(-pelvis_error / sigma) + torch.exp(-torso_error / sigma)

# ---------------------------------------------------------
# 3. POSTURAL STABILITY
# ---------------------------------------------------------
def postural_stability(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body
    
    local_ang_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getAngularVelocity())
    local_lin_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())
    
    xy_ang_norm = torch.tensor(np.linalg.norm([local_ang_vel.x(), local_ang_vel.y()]), device=env.device)
    z_lin_sq = torch.tensor(local_lin_vel.z() ** 2, device=env.device)
    
    return (torch.exp(-xy_ang_norm * 5.0) + torch.exp(-z_lin_sq * 10.0)) / 2.0

# ---------------------------------------------------------
# 4. BASE HEIGHT TRACKING (Adaptive Crouching)
# ---------------------------------------------------------
def base_height_tracking(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
    target_height: float = 1.05,
    max_lin_vel: float = 2.0,
    gamma_tb: float = 0.05,
    beta_tb: float = 100.0,
) -> torch.Tensor:
    """ Tracking of linear velocity commands (xy axes) combined with adaptive crouching based on forward speed. The faster the command, the more the robot should crouch to maintain stability. """

    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body
    
    # 1. Calculate Stance Mask using phase from observations
    phase = obs.get_gait_phase(env)
    sin_pos = np.sin(2 * np.pi * phase)
    
    stance_mask = np.array([
        1.0 if sin_pos >= -0.1 else 0.0, # Left
        1.0 if sin_pos < 0.1 else 0.0    # Right
    ])
    
    # 2. Get feet Z heights
    foot_z_world = np.array([
        robot.left_foot_body.getPosition().z(), 
        robot.right_foot_body.getPosition().z()
    ])
    
    # 3. Handling jumping
    if np.sum(stance_mask) > 0:
        stance_foot_z = np.sum(foot_z_world * stance_mask) / np.sum(stance_mask)
    else:
        stance_foot_z = np.mean(foot_z_world) # fallback if jumping
        
    live_pelvis_height = pelvis.getPosition().z() - stance_foot_z
    actual_crouch = target_height - live_pelvis_height
    
    command = env.command_manager.get_command(command_name)

    # by adding .item(), you are telling PyTorch: "Reach inside the Tensor, extract the raw number, and give it to me as a standard Python float."
    vt_cmd = torch.linalg.norm(command[:2]).item()
    g_scale = vt_cmd / max_lin_vel
    
    desired_crouch = gamma_tb * target_height * g_scale
    crouch_error = actual_crouch - desired_crouch
    
    return torch.tensor(np.exp(-beta_tb * (crouch_error ** 2)), device=env.device, dtype=torch.float32)

# ---------------------------------------------------------
# 5. ACTION SMOOTHNESS (Action Rate & Jerk)
# ---------------------------------------------------------
class action_rate(ManagerTermBase):
    """Penalizes first-order smoothness, second-order jerk, and action magnitude."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.last_action = None
        self.last_last_action = None

    def reset(self):
        self.last_action = None
        self.last_last_action = None

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        current = env.action_manager.action

        if self.last_action is None or self.last_last_action is None:
            self.last_action = current.clone()
            self.last_last_action = current.clone()
            return torch.tensor(0.0, device=env.device, dtype=torch.float32)

        # Omar's exact terms: first-order difference, jerk, and magnitude.
        term_1 = torch.sum(torch.square(self.last_action - current))
        term_2 = torch.sum(torch.square(current + self.last_last_action - 2.0 * self.last_action))
        term_3 = 0.05 * torch.sum(torch.abs(current))

        self.last_last_action = self.last_action.clone()
        self.last_action = current.clone()

        return term_1 + term_2 + term_3


# ---------------------------------------------------------
# 6. FEET AIR TIME (Stateful Class Reward)
# ---------------------------------------------------------

# This is a perfect example of why we needed to create ManagerTermBase. This reward needs to remember how long each foot has been in the air, and it needs to reset that timer when the robot falls and resets. By making it a class that inherits from ManagerTermBase, we get all that for free!
# The Stateful Class: Notice how feet_air_time is a class that inherits from ManagerTermBase? This is the officially sanctioned way in agxcave to handle memory. We define self.air_time in __init__, we clear it in reset(), and we do the math in __call__().
class feet_air_time(ManagerTermBase):
    """
    Computes the reward based on the time the feet spend in the air before making contact.
        
    The reward encourages longer step durations by penalizing short air times and rewarding 
    feet that stay airborne for longer. It only applies the reward when a foot makes 
    contact after being in the air.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Give the reward permanent memory!
        self.air_time = torch.zeros(2, device=self.device, dtype=torch.float32)
        self.last_contact = torch.zeros(2, device=self.device, dtype=torch.bool)

    def reset(self):
        """Called automatically by agxcave when the robot falls and resets."""
        self.air_time.zero_()
        self.last_contact.zero_()

    def __call__(self, env: ManagerBasedEnv, robot_cfg: SceneEntityCfg) -> torch.Tensor:
        robot: UnitreeH1 = self._env.scene.assets[robot_cfg.name]
        
        # 1. Get Force Contacts
        foot_forces = contact_utils.foot_contact_forces(self._env, robot_cfg)
        current_contact = torch.tensor(foot_forces[:, 2] > 1.0, device=self.device, dtype=torch.bool)

        
        # 2. Get Stance Mask
        phase = obs.get_gait_phase(self._env)
        sin_pos = np.sin(2 * np.pi * phase)

        stance_mask = torch.tensor([sin_pos >= -0.1, sin_pos < 0.1], device=self.device, dtype=torch.bool)
        
        # 3. Omar's Debounce Filter & Logic
        # this logic is a bit tricky, so let's break it down: current_contact is whether we're currently sensing contact. stance_mask is whether we should be in contact according to the gait phase. last_contact is whether we were in contact on the last step. The debounce filter says: if we're currently in the air but should be on the ground (according to the gait), we don't trust that contact reading and we keep counting air time until we get a reliable contact reading. This prevents false positives from noisy contact readings during stance phases. 

        contact_filtered = current_contact | stance_mask | self.last_contact
        self.last_contact = current_contact.clone()
        
        first_contact = (self.air_time > 0.0) & contact_filtered
        self.air_time += self._env.step_dt
        
        # Compute the reward: 
        # - Positive when a foot stays in the air longer than 0.5s before touching down
        # np.clip gives the actual value if feet_air_time is between 0 and 0.5 but clips values larger than 0.5 to not reward the robot for just lifting a leg and keeping it in the air forever.

        rew_airTime = torch.clip(self.air_time, 0.0, 0.5) * first_contact
        
        # Reset air-time counter for feet that made contact
        self.air_time *= ~contact_filtered
        
        return torch.sum(rew_airTime)

# ---------------------------------------------------------
# 7. FOOT CONTACT STRIKES
# ---------------------------------------------------------
def contact(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Rewards striking the ground at the correct phase, penalizes striking early."""
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    # Get Force
    foot_forces = contact_utils.foot_contact_forces(env, robot_cfg)
    is_contacting = torch.tensor(foot_forces[:, 2] > 1.0, device=env.device, dtype=torch.float32)
    
    # Get Phase Mask
    phase = obs.get_gait_phase(env)
    sin_pos = np.sin(2 * np.pi * phase)

    is_stance = torch.tensor([1.0 if sin_pos >= -0.1 else 0.0, 1.0 if sin_pos < 0.1 else 0.0], device=env.device)
    
    # Omar's reward logic
    res = torch.where(is_contacting == is_stance, 1.0, -0.3)
    return torch.mean(res)

# ---------------------------------------------------------
# 8. LIMB SYNCHRONIZATION
# ---------------------------------------------------------
def limb_synchronization(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma: float = 0.25
) -> torch.Tensor:
    """Cross-limb (Left Hip to Right Shoulder) synchronization."""
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    # Fetch exactly the 4 joints we need
    lh = robot.joint_interface.positions(["unitreeH1.left_hip_pitch_joint"])["unitreeH1.left_hip_pitch_joint"]
    rh = robot.joint_interface.positions(["unitreeH1.right_hip_pitch_joint"])["unitreeH1.right_hip_pitch_joint"]
    ls = robot.joint_interface.positions(["unitreeH1.left_shoulder_pitch_joint"])["unitreeH1.left_shoulder_pitch_joint"]
    rs = robot.joint_interface.positions(["unitreeH1.right_shoulder_pitch_joint"])["unitreeH1.right_shoulder_pitch_joint"]

    
    err1 = (lh - rs) ** 2
    err2 = (rh - ls) ** 2
    
    return torch.tensor(np.exp(-err1 / sigma) + np.exp(-err2 / sigma), device=env.device, dtype=torch.float32)

# ---------------------------------------------------------
# 9. GENERAL REST POSE PENALTY (Upper, Lower, Torso)
# ---------------------------------------------------------
def rest_pose_penalty(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    joint_names: Sequence[str] = []
) -> torch.Tensor:
    """
    Consolidates Omar's _reward_lower_rest_pose, _reward_upper_rest_pose, 
    and _reward_torso_rest_pose into one highly reusable function!
    """

    # this will take the correct joints from the walking_cfg! They will be in joint names there: left and right hip yaw, left and right hip roll and torso. These are the 5 joints which we want to stay at 0.0 always and penalize deviations.
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    positions = robot.joint_interface.positions(joint_names)
    pos_array = torch.tensor([positions[j] for j in joint_names], device=env.device, dtype=torch.float32)
    
    # Omar penalized deviation from 0.0 for these specific joints
    return torch.sum(torch.square(pos_array))

# ---------------------------------------------------------
# 10. JOINT VELOCITY PENALTY
# ---------------------------------------------------------
def dof_vel_penalty(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalizes excessive joint velocity across the entire robot."""
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    # Fetch all joint velocities
    velocities = robot.joint_interface.velocities(robot.cfg.joint_names)
    vel_array = torch.tensor([velocities[j] for j in robot.cfg.joint_names], device=env.device, dtype=torch.float32)
    
    return torch.sum(torch.square(vel_array))


# ---------------------------------------------------------
# 11. FEET CLEARANCE (Stateful Class Reward)
# ---------------------------------------------------------
class feet_clearance(ManagerTermBase):
    """
    Encourages the swing foot to reach a target clearance height during the swing phase.
    Based on gait cycle phase and foot clearance dynamics.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.feet_height = torch.zeros(2, device=self.device, dtype=torch.float32)
        self.last_feet_z = torch.zeros(2, device=self.device, dtype=torch.float32)

    def reset(self):
        self.feet_height.zero_()
        self.last_feet_z.zero_()

    def __call__(
        self, 
        env: ManagerBasedEnv,
        robot_cfg: SceneEntityCfg, 
        command_name: str, 
        max_lin_vel: float = 2.0
    ) -> torch.Tensor:
        robot: UnitreeH1 = self._env.scene.assets[robot_cfg.name]
        
        # 1. Contact Detection (> 0.1 N)
        foot_forces = contact_utils.foot_contact_forces(self._env, robot_cfg)
        contact_mask = torch.tensor(foot_forces[:, 2] > 0.1, device=self.device, dtype=torch.bool)
        
        # 2. Track Vertical Displacement
        current_feet_z = torch.tensor([
            robot.left_foot_body.getPosition().z(), 
            robot.right_foot_body.getPosition().z()
        ], device=self.device, dtype=torch.float32)
        
        # Prevent massive spikes on frame 1
        if torch.sum(self.last_feet_z) == 0.0:
            self.last_feet_z = current_feet_z.clone()
            
        delta_z = current_feet_z - self.last_feet_z
        self.feet_height += delta_z
        self.last_feet_z = current_feet_z.clone()
        
        # 3. Phase and Swing Mask
        phase = obs.get_gait_phase(self._env)
        sin_pos = np.sin(2 * np.pi * phase)
        
        stance_mask = torch.tensor([sin_pos >= -0.1, sin_pos < 0.1], device=self.device, dtype=torch.float32)
        swing_mask = 1.0 - stance_mask
        
        # 4. Target height scaling based on command speed
        command = self._env.command_manager.get_command(command_name)
        v_cmd = torch.linalg.norm(command[:2]).item()
        scale = min(1.0, v_cmd / max_lin_vel)
        target_clearance = 0.06 * scale
        
       # 5. Omar's active hard reward: close enough or not
        height_close = torch.abs(self.feet_height - target_clearance) <= 0.01
        reward = height_close.to(torch.float32) * swing_mask
        
        # 6. Reset accumulator on ground contact
        self.feet_height[contact_mask] = 0.0
        
        return torch.sum(reward)

# ---------------------------------------------------------
# 12. JOINT POSITION TRACKING
# ---------------------------------------------------------
def joint_position_tracking(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ref_p: Sequence[float] = [],
    beta_p: float = -2.0,
    gamma_p: float = 0.2,
    c1: float = 0.0,
    c2: float = 0.5
) -> torch.Tensor:
    """
    Reward encouraging accurate joint position tracking with velocity-based stride adaptation.
    """

    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    positions = robot.joint_interface.positions(robot.cfg.joint_names)
    velocities = robot.joint_interface.velocities(robot.cfg.joint_names)
    
    dof_p = torch.tensor([positions[j] for j in robot.cfg.joint_names], device=env.device, dtype=torch.float32)
    dof_v = torch.tensor([velocities[j] for j in robot.cfg.joint_names], device=env.device, dtype=torch.float32)
    ref_tensor = torch.tensor(list(ref_p.values()), device=env.device, dtype=torch.float32)
    
    pos_error = ref_tensor - dof_p
    vel_weight = torch.exp(-torch.abs(dof_v))
    weighted_error = pos_error * vel_weight
    error_norm_squared = torch.sum(weighted_error ** 2)
    
    reward = torch.exp(beta_p * error_norm_squared) - gamma_p * torch.clip(error_norm_squared, c1, c2)
    return reward

# ---------------------------------------------------------
# 13. ORIENTATION PENALTY
# ---------------------------------------------------------
def orientation(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """
    Penalizes the robot for tilting away from upright gravity alignment. If the robot is perfectly upright (aligned with gravity), the X and Y components of gravity_orientation should be close to 0, and only the Z component should be dominant.If the robot leans or tilts, the X and Y components will grow, increasing the reward value (which might be used as a penalty).
    """
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    pelvis = robot.ref_body
    
    gravity_world = agx.Vec3(0.0, 0.0, -1.0)
    proj_grav = pelvis.getFrame().transformVectorToLocal(gravity_world)
    
    # Perfect upright posture means proj_grav = [0, 0, -1]. X and Y should be 0.
    return torch.sum(torch.square(torch.tensor([proj_grav.x(), proj_grav.y()], device=env.device)))

# ---------------------------------------------------------
# 14. ANGULAR MOMENTUM REGULARIZATION
# ---------------------------------------------------------
def angular_momentum_regularization(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Encourages the upper body to counter-balance the lower body's momentum."""
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    L_total = np.zeros(3)
    for rb in robot._bodies:
        L = rb.getAngularMomentum()
        L_total += np.array([L.x(), L.y(), L.z()])
        
    L_norm_sq = np.dot(L_total, L_total)
    return torch.tensor(np.exp(-L_norm_sq / 5.0), device=env.device, dtype=torch.float32)

# ---------------------------------------------------------
# 15. COLLISION PENALTY
# ---------------------------------------------------------
def collision(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    penalize_body_names: Sequence[str] = ["hip", "knee", "torso"]
) -> torch.Tensor:
 
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    body_forces = contact_utils.body_contact_forces(env, robot_cfg)
    collisions = 0

    for rb in robot._bodies:
        if any(bad_name in rb.getName() for bad_name in penalize_body_names):
            total_force = body_forces.get(rb.getName(), np.zeros(3, dtype=np.float32))
            if np.linalg.norm(total_force) > 0.1:
                collisions += 1

    return torch.tensor(collisions, device=env.device, dtype=torch.float32)

# ---------------------------------------------------------
# 16. JOINT ACCELERATION (Stateful memory)
# ---------------------------------------------------------
class dof_acc(ManagerTermBase):
    """Penalizes joint acceleration using resettable per-episode velocity history."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.last_dof_v = None

    def reset(self):
        self.last_dof_v = None

    def __call__(
        self,
        env: ManagerBasedEnv,
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        robot: UnitreeH1 = env.scene.assets[robot_cfg.name]

        velocities = robot.joint_interface.velocities(robot.cfg.joint_names)
        dof_v = torch.tensor([velocities[j] for j in robot.cfg.joint_names], device=env.device, dtype=torch.float32)

        if self.last_dof_v is None:
            self.last_dof_v = dof_v.clone()
            return torch.tensor(0.0, device=env.device, dtype=torch.float32)

        acc = (self.last_dof_v - dof_v) / env.step_dt
        self.last_dof_v = dof_v.clone()

        return torch.sum(torch.square(acc))

# ---------------------------------------------------------
# 17. REST ALIGNMENT (Combines Hip and Shoulder)
# ---------------------------------------------------------
def rest_alignment(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    align_joint_names: Sequence[str] = [],
    ref_p: Sequence[float] = []
) -> torch.Tensor:
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    # 1. Fetch ALL position errors to calculate global diff
    positions = robot.joint_interface.positions(robot.cfg.joint_names)
    dof_p = torch.tensor([positions[j] for j in robot.cfg.joint_names], device=env.device, dtype=torch.float32)
    ref_tensor = torch.tensor(list(ref_p.values()), device=env.device, dtype=torch.float32)
    diff_norm = torch.linalg.norm(dof_p - ref_tensor)
    
    # 2. Fetch specific target joints (e.g. Yaw/Roll of Hip)
    align_p = torch.tensor([positions[j] for j in align_joint_names], device=env.device, dtype=torch.float32)
    yaw_roll_norm = torch.linalg.norm(align_p)
    
    # Omar's exact mathematical clip and exp
    clipped_val = torch.clip(yaw_roll_norm - 0.1, 0.0, 50.0)
    reward = torch.exp(-clipped_val * 100.0) - (0.01 * diff_norm)
    return reward

# ---------------------------------------------------------
# 18. TORQUE & TORQUE LIMITS
# ---------------------------------------------------------

def torques(
    env: ManagerBasedEnv, 
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    # The safe list keeps the physics engine from crashing!
    actuated_names = list(robot.joint_interface.actuated_joints.keys())
    
    efforts_dict = robot.joint_interface.joint_efforts(actuated_names)
    applied_torques = torch.tensor(list(efforts_dict.values()), device=env.device, dtype=torch.float32)
    
    return torch.sum(torch.square(applied_torques))

def torque_limits(
    env: ManagerBasedEnv, 
    soft_ratio: float = 1.0,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    robot: UnitreeH1 = env.scene.assets[robot_cfg.name]
    
    # 1. Safe list of motorized joints
    actuated_names = list(robot.joint_interface.actuated_joints.keys())
    
    # 2. Get current torques
    efforts_dict = robot.joint_interface.joint_efforts(actuated_names)
    applied_torques = torch.tensor(list(efforts_dict.values()), device=env.device, dtype=torch.float32)
    
    # 3. Get the TRUE limits from the physics engine!
    # joint_effort_limits returns a tuple of (min_limit, max_limit). We take the max limit (index 1).
    limits_dict = robot.joint_interface.joint_effort_limits(actuated_names)
    max_limits = [abs(limits_dict[name][1]) for name in actuated_names]
    limits_tensor = torch.tensor(max_limits, device=env.device, dtype=torch.float32)
    
    # 4. Calculate penalty
    out_of_limits = torch.clip(torch.abs(applied_torques) - (limits_tensor * soft_ratio), min=0.0)
    return torch.sum(out_of_limits)
