import torch
import numpy as np
import agx
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.sensors import ContactSensor
from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import UNITREE_H1_FOOT_BODY_NAMES
from agxcave.agxenvs.manager_based_env import ManagerBasedEnv
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
import agxcave.agxtasks.locomotion.mdp.observations as obs

from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from typing import Mapping, Sequence, cast


# ---------------------------------------------------------
# 1. LINEAR VELOCITY TRACKING
# ---------------------------------------------------------
def tracking_lin_vel_x(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_name: str = "base_velocity",
    sigma: float = 0.25,
) -> torch.Tensor:
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])
    pelvis = robot.ref_body

    local_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())
    local_vel_x, _, _ = local_vel
    vx = torch.tensor(local_vel_x, device=env.device, dtype=torch.float32)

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
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])
    pelvis = robot.ref_body

    local_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())
    local_vel_x, local_vel_y, _ = local_vel
    local_vel_x = torch.tensor(local_vel_x, device=env.device, dtype=torch.float32)
    local_vel_y = torch.tensor(local_vel_y, device=env.device, dtype=torch.float32)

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
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])
    pelvis = robot.ref_body

    local_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())
    _, local_vel_y, _ = local_vel
    vy = torch.tensor(local_vel_y, device=env.device, dtype=torch.float32)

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
    sigma: float = 0.25,
) -> torch.Tensor:
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])
    pelvis = robot.ref_body

    pelvis_ang_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getAngularVelocity())
    torso = next((rb for rb in robot._bodies if rb.getName().endswith("torso_link")), pelvis)
    torso_ang_vel = torso.getFrame().transformVectorToLocal(torso.getAngularVelocity())

    target_yaw_vel = env.command_manager.get_command(command_name)[2]

    _, _, pelvis_yaw_vel = pelvis_ang_vel
    _, _, torso_yaw_vel = torso_ang_vel
    pelvis_error = torch.square(target_yaw_vel - pelvis_yaw_vel)
    torso_error = torch.square(target_yaw_vel - torso_yaw_vel)

    return torch.exp(-pelvis_error / sigma) + torch.exp(-torso_error / sigma)


# ---------------------------------------------------------
# 3. POSTURAL STABILITY
# ---------------------------------------------------------
def postural_stability(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])
    pelvis = robot.ref_body

    local_ang_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getAngularVelocity())
    local_lin_vel = pelvis.getFrame().transformVectorToLocal(pelvis.getVelocity())

    local_ang_vel_x, local_ang_vel_y, _ = local_ang_vel
    _, _, local_lin_vel_z = local_lin_vel
    xy_ang_norm = torch.tensor(np.linalg.norm([local_ang_vel_x, local_ang_vel_y]), device=env.device)
    z_lin_sq = torch.tensor(local_lin_vel_z**2, device=env.device)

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
    """Tracking of linear velocity commands (xy axes) combined with adaptive crouching based on forward speed. The faster the command, the more the robot should crouch to maintain stability."""

    robot = cast(Articulation, env.scene.assets[robot_cfg.name])
    pelvis = robot.ref_body

    # 1. Calculate Stance Mask using phase from observations
    phase = obs.get_gait_phase(env)
    sin_pos = np.sin(2 * np.pi * phase)

    stance_mask = np.array(
        [
            1.0 if sin_pos >= -0.1 else 0.0,  # Left
            1.0 if sin_pos < 0.1 else 0.0,  # Right
        ]
    )

    # 2. Get feet Z heights
    left_foot_body = robot.get_rigid_body(UNITREE_H1_FOOT_BODY_NAMES[0])
    right_foot_body = robot.get_rigid_body(UNITREE_H1_FOOT_BODY_NAMES[1])
    _, _, left_foot_z = left_foot_body.getPosition()
    _, _, right_foot_z = right_foot_body.getPosition()
    foot_z_world = np.array(
        [
            left_foot_z,
            right_foot_z,
        ]
    )

    # 3. Handling jumping
    if np.sum(stance_mask) > 0:
        stance_foot_z = np.sum(foot_z_world * stance_mask) / np.sum(stance_mask)
    else:
        stance_foot_z = np.mean(foot_z_world)  # fallback if jumping

    _, _, pelvis_z = pelvis.getPosition()
    live_pelvis_height = pelvis_z - stance_foot_z
    actual_crouch = target_height - live_pelvis_height

    command = env.command_manager.get_command(command_name)

    vt_cmd = torch.linalg.norm(command[:2]).item()
    g_scale = vt_cmd / max_lin_vel

    desired_crouch = gamma_tb * target_height * g_scale
    crouch_error = actual_crouch - desired_crouch

    return torch.tensor(np.exp(-beta_tb * (crouch_error**2)), device=env.device, dtype=torch.float32)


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

        # first-order difference, jerk, and magnitude.
        term_1 = torch.sum(torch.square(self.last_action - current))
        term_2 = torch.sum(torch.square(current + self.last_last_action - 2.0 * self.last_action))
        term_3 = 0.05 * torch.sum(torch.abs(current))

        self.last_last_action = self.last_action.clone()
        self.last_action = current.clone()

        return term_1 + term_2 + term_3


# ---------------------------------------------------------
# 6. FEET AIR TIME (Stateful Class Reward)
# ---------------------------------------------------------


# Stateful reward term: tracks per-foot air time across control steps and resets each episode.
class feet_air_time(ManagerTermBase):
    """
    Computes the reward based on the time the feet spend in the air before making contact.

    The reward encourages longer step durations by penalizing short air times and rewarding
    feet that stay airborne for longer. It only applies the reward when a foot makes
    contact after being in the air.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.air_time = torch.zeros(2, device=self.device, dtype=torch.float32)
        self.last_contact = torch.zeros(2, device=self.device, dtype=torch.bool)

    def reset(self):
        """Called automatically by agxcave when the robot falls and resets."""
        self.air_time.zero_()
        self.last_contact.zero_()

    def __call__(
        self,
        env: ManagerBasedEnv,
        robot_cfg: SceneEntityCfg,
        contact_sensor_name: str = "contact_sensor",
    ) -> torch.Tensor:
        # 1. Get Force Contacts
        sensor = cast(ContactSensor, self._env.scene.sensors[contact_sensor_name])
        foot_forces = sensor.net_forces(UNITREE_H1_FOOT_BODY_NAMES)
        current_contact = torch.tensor(foot_forces[:, 2] > 1.0, device=self.device, dtype=torch.bool)

        # 2. Get Stance Mask
        phase = obs.get_gait_phase(self._env)
        sin_pos = np.sin(2 * np.pi * phase)

        stance_mask = torch.tensor([sin_pos >= -0.1, sin_pos < 0.1], device=self.device, dtype=torch.bool)

        # 3. Phase-assisted contact detection. A foot is considered in contact
        # when the sensor reports contact, the gait expects stance, or it was
        # in contact on the preceding step. This stabilizes touchdown timing
        # against brief sensor noise while keeping the reward phase-aligned.

        contact_filtered = current_contact | stance_mask | self.last_contact
        self.last_contact = current_contact.clone()

        first_contact = (self.air_time > 0.0) & contact_filtered
        self.air_time += self._env.step_dt

        # Compute the reward:
        # - Increases with air time up to 0.5 s before the detected touchdown.
        # - Values beyond 0.5 s are clipped so a foot cannot be rewarded for
        #   remaining airborne indefinitely.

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
    contact_sensor_name: str = "contact_sensor",
) -> torch.Tensor:
    """Rewards striking the ground at the correct phase, penalizes striking early."""
    # Get Force
    sensor = cast(ContactSensor, env.scene.sensors[contact_sensor_name])
    foot_forces = sensor.net_forces(UNITREE_H1_FOOT_BODY_NAMES)
    is_contacting = torch.tensor(foot_forces[:, 2] > 1.0, device=env.device, dtype=torch.float32)

    # Get Phase Mask
    phase = obs.get_gait_phase(env)
    sin_pos = np.sin(2 * np.pi * phase)

    is_stance = torch.tensor([1.0 if sin_pos >= -0.1 else 0.0, 1.0 if sin_pos < 0.1 else 0.0], device=env.device)

    res = torch.where(is_contacting == is_stance, 1.0, -0.3)
    return torch.mean(res)


# ---------------------------------------------------------
# 8. LIMB SYNCHRONIZATION
# ---------------------------------------------------------
def limb_synchronization(
    env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), sigma: float = 0.25
) -> torch.Tensor:
    """Cross-limb (Left Hip to Right Shoulder) synchronization."""
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])

    # Fetch exactly the 4 joints we need
    lh = robot.joint_interface.positions(["left_hip_pitch_joint"])["left_hip_pitch_joint"]
    rh = robot.joint_interface.positions(["right_hip_pitch_joint"])["right_hip_pitch_joint"]
    ls = robot.joint_interface.positions(["left_shoulder_pitch_joint"])["left_shoulder_pitch_joint"]
    rs = robot.joint_interface.positions(["right_shoulder_pitch_joint"])["right_shoulder_pitch_joint"]

    err1 = (lh - rs) ** 2
    err2 = (rh - ls) ** 2

    return torch.tensor(np.exp(-err1 / sigma) + np.exp(-err2 / sigma), device=env.device, dtype=torch.float32)


# ---------------------------------------------------------
# 9. GENERAL REST POSE PENALTY (Upper, Lower, Torso)
# ---------------------------------------------------------
def rest_pose_penalty(
    env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), joint_names: Sequence[str] | None = None
) -> torch.Tensor:
    """
    Combines lower-body, upper-body, and torso rest-pose penalties
    """

    # Joints: left and right hip yaw, left and right hip roll and torso.
    # These are the 5 joints which we want to stay at 0.0 always and penalize deviations.
    if joint_names is None:
        joint_names = ()

    robot = cast(Articulation, env.scene.assets[robot_cfg.name])

    positions = robot.joint_interface.positions(joint_names)
    pos_array = torch.tensor([positions[j] for j in joint_names], device=env.device, dtype=torch.float32)

    # penalized deviation from 0.0 for these specific joints
    return torch.sum(torch.square(pos_array))


# ---------------------------------------------------------
# 10. JOINT VELOCITY PENALTY
# ---------------------------------------------------------
def dof_vel_penalty(
    env: ManagerBasedEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalizes excessive joint velocity across the entire robot."""
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])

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
        max_lin_vel: float = 2.0,
        contact_sensor_name: str = "contact_sensor",
    ) -> torch.Tensor:
        robot = cast(Articulation, self._env.scene.assets[robot_cfg.name])

        # 1. Contact Detection (> 0.1 N)
        sensor = cast(ContactSensor, self._env.scene.sensors[contact_sensor_name])
        foot_forces = sensor.net_forces(UNITREE_H1_FOOT_BODY_NAMES)
        contact_mask = torch.tensor(foot_forces[:, 2] > 0.1, device=self.device, dtype=torch.bool)

        # 2. Track Vertical Displacement
        left_foot_body = robot.get_rigid_body(UNITREE_H1_FOOT_BODY_NAMES[0])
        right_foot_body = robot.get_rigid_body(UNITREE_H1_FOOT_BODY_NAMES[1])
        _, _, left_foot_z = left_foot_body.getPosition()
        _, _, right_foot_z = right_foot_body.getPosition()
        current_feet_z = torch.tensor(
            [
                left_foot_z,
                right_foot_z,
            ],
            device=self.device,
            dtype=torch.float32,
        )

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

        # 5. active hard reward: close enough or not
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
    ref_p: Mapping[str, float] | None = None,
    beta_p: float = -2.0,
    gamma_p: float = 0.2,
    c1: float = 0.0,
    c2: float = 0.5,
) -> torch.Tensor:
    """
    Reward encouraging accurate joint position tracking with velocity-based stride adaptation.
    """

    robot = cast(Articulation, env.scene.assets[robot_cfg.name])

    positions = robot.joint_interface.positions(robot.cfg.joint_names)
    velocities = robot.joint_interface.velocities(robot.cfg.joint_names)

    if ref_p is None:
        ref_p = {}

    dof_p = torch.tensor([positions[j] for j in robot.cfg.joint_names], device=env.device, dtype=torch.float32)
    dof_v = torch.tensor([velocities[j] for j in robot.cfg.joint_names], device=env.device, dtype=torch.float32)
    ref_tensor = torch.tensor([ref_p[j] for j in robot.cfg.joint_names], device=env.device, dtype=torch.float32)

    pos_error = ref_tensor - dof_p
    vel_weight = torch.exp(-torch.abs(dof_v))
    weighted_error = pos_error * vel_weight
    error_norm_squared = torch.sum(weighted_error**2)

    reward = torch.exp(beta_p * error_norm_squared) - gamma_p * torch.clip(error_norm_squared, c1, c2)
    return reward


# ---------------------------------------------------------
# 13. ORIENTATION PENALTY
# ---------------------------------------------------------
def orientation(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """
    Penalizes the robot for tilting away from upright gravity alignment. If the robot is perfectly upright (aligned with gravity), the X and Y components of gravity_orientation should be close to 0, and only the Z component should be dominant. If the robot leans or tilts, the X and Y components will grow, increasing the reward value (which might be used as a penalty).
    """
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])
    pelvis = robot.ref_body

    gravity_world = agx.Vec3(0.0, 0.0, -1.0)
    proj_grav = pelvis.getFrame().transformVectorToLocal(gravity_world)

    # Perfect upright posture means proj_grav = [0, 0, -1]. X and Y should be 0.
    proj_grav_x, proj_grav_y, _ = proj_grav
    return torch.sum(torch.square(torch.tensor([proj_grav_x, proj_grav_y], device=env.device)))


# ---------------------------------------------------------
# 14. ANGULAR MOMENTUM REGULARIZATION
# ---------------------------------------------------------
def angular_momentum_regularization(
    env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Encourages the upper body to counter-balance the lower body's momentum."""
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])

    L_total = np.zeros(3)
    for rb in robot._bodies:
        L = rb.getAngularMomentum()
        L_total += np.array([*L], dtype=np.float64)

    L_norm_sq = np.dot(L_total, L_total)
    return torch.tensor(np.exp(-L_norm_sq / 5.0), device=env.device, dtype=torch.float32)


# ---------------------------------------------------------
# 15. COLLISION PENALTY
# ---------------------------------------------------------
def collision(
    env: ManagerBasedEnv,
    penalize_body_names: Sequence[str] = ["hip", "knee", "torso"],
    contact_sensor_name: str = "contact_sensor",
) -> torch.Tensor:
    collisions = 0
    sensor = cast(ContactSensor, env.scene.sensors[contact_sensor_name])
    body_forces = sensor.net_forces()

    for body_name, total_force in zip(sensor.cfg.body_names, body_forces):
        if any(bad_name in body_name for bad_name in penalize_body_names):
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
        robot = cast(Articulation, env.scene.assets[robot_cfg.name])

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
    align_joint_names: Sequence[str] | None = None,
    ref_p: Mapping[str, float] | None = None,
) -> torch.Tensor:
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])

    if align_joint_names is None:
        align_joint_names = ()
    if ref_p is None:
        ref_p = {}

    # 1. Fetch ALL position errors to calculate global diff
    positions = robot.joint_interface.positions(robot.cfg.joint_names)
    dof_p = torch.tensor([positions[j] for j in robot.cfg.joint_names], device=env.device, dtype=torch.float32)
    ref_tensor = torch.tensor([ref_p[j] for j in robot.cfg.joint_names], device=env.device, dtype=torch.float32)
    diff_norm = torch.linalg.norm(dof_p - ref_tensor)

    # 2. Fetch specific target joints (e.g. Yaw/Roll of Hip)
    align_p = torch.tensor([positions[j] for j in align_joint_names], device=env.device, dtype=torch.float32)
    yaw_roll_norm = torch.linalg.norm(align_p)

    clipped_val = torch.clip(yaw_roll_norm - 0.1, 0.0, 50.0)
    reward = torch.exp(-clipped_val * 100.0) - (0.01 * diff_norm)
    return reward


# ---------------------------------------------------------
# 18. TORQUE PENALTY
# ---------------------------------------------------------


def torques(env: ManagerBasedEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    robot = cast(Articulation, env.scene.assets[robot_cfg.name])

    # Query only motorized joints for their applied efforts.
    actuated_names = list(robot.joint_interface.actuated_joints.keys())

    efforts_dict = robot.joint_interface.joint_efforts(actuated_names)
    applied_torques = torch.tensor(list(efforts_dict.values()), device=env.device, dtype=torch.float32)

    return torch.sum(torch.square(applied_torques))
