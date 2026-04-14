from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.terrains import TerrainModelCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs import mdp as core_mdp

# Import our custom math and the Humanoid asset blueprint
from agxcave.agxtasks.humanoid.mdp import observations as humanoid_mdp_obs
from agxcave.agxenvs.assets.Humanoid.humanoid_cfg import HumanoidCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg

from agxcave.agxtasks.humanoid.mdp.actions.humanoid_action_cfg import HumanoidJointPositionActionCfg

from agxcave.agxenvs.managers.manager_term_cfg import RewardTermCfg
from agxcave.agxtasks.humanoid.mdp.commands.velocity_command_cfg import UniformVelocityCommandCfg

# Your exact alias for the rewards file
from agxcave.agxtasks.humanoid.mdp import rewards as humanoid_mdp

from agxcave.agxenvs.managers import TerminationTermCfg, CurriculumTermCfg, EventTermCfg
from agxcave.agxtasks.humanoid.mdp import terminations as humanoid_terms
from agxcave.agxtasks.humanoid.mdp import curriculums as humanoid_curriculums



# =========================================================================
# CONSTANTS 
# =========================================================================


@configclass
class SceneCfg(InteractiveSceneCfg):
    """The objects that physically exist in the simulation."""
    viewer = ViewerCfg(
        eye=(3.0, 3.0, 3.0),
        center=(0.0, 0.0, 1.0),
        up=(0.0, 0.0, 1.0),
    )
    
    # Spawn the robot using our custom blueprint!
    robot = HumanoidCfg()

    # For now, a simple flat terrain for walking
    terrain = TerrainModelCfg(
        terrain_material="dirt_1",
        render_heights=False,
        num_elements_x=100,
        num_elements_y=100,
        element_size=0.5,
    )

@configclass
class ActionCfg:
    """How the neural network controls the robot."""
    
    joint_pos = HumanoidJointPositionActionCfg(
        asset_name="robot",
        joint_names=HumanoidCfg.joint_names,
        
        # Matches Omar's 'action_scale = 0.25' exactly
        scale=0.25, 

        ref_p=HumanoidCfg.joint_positions,
        
        # ADD THIS TO REPLICATE OMAR'S [-10.0, 10.0] ACTION SPACE!
        # This tells agxcave to automatically build a Box space and clip the network outputs.
        clip={j: (-10.0, 10.0) for j in HumanoidCfg.joint_names}
    )

@configclass
class ObservationsCfg:
    """What the neural network is allowed to 'see'."""
    @configclass
    class WalkPolicyCfg(ObservationGroupCfg):
        
        base_lin_vel = ObservationTermCfg(
            func=humanoid_mdp_obs.base_lin_vel,
            params={"robot_cfg": SceneEntityCfg(name="robot")},
        )
        base_ang_vel = ObservationTermCfg(
            func=humanoid_mdp_obs.base_ang_vel,
            params={"robot_cfg": SceneEntityCfg(name="robot")},
        )
        commands = ObservationTermCfg(
            func=core_mdp.generated_commands, 
            params={"command_name": "base_velocity"},
        )
        projected_gravity = ObservationTermCfg(
            func=humanoid_mdp_obs.projected_gravity,
            params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        dof_pos_rel = ObservationTermCfg(
            func=humanoid_mdp_obs.joint_pos_rel,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
                "joint_names": HumanoidCfg.joint_names,
                "ref_p": HumanoidCfg.joint_positions
            },
        )
        dof_vel = ObservationTermCfg(
            func=core_mdp.robot_joint_velocities, 
            params={
                "asset_cfg": core_mdp.SceneEntityCfg(name="robot"), 
                "joint_names": HumanoidCfg.joint_names
            },
        )
        last_actions = ObservationTermCfg(
            func=core_mdp.last_action 
        )
        sin_cos_phase = ObservationTermCfg(
            func=humanoid_mdp_obs.gait_phase,
        )
        stance_mask = ObservationTermCfg(
            func=humanoid_mdp_obs.stance_mask,
        )
        foot_contact = ObservationTermCfg(
            func=humanoid_mdp_obs.foot_contact
        )

    # Instantiate the policy observation group
    policy: WalkPolicyCfg = WalkPolicyCfg()


@configclass
class CommandsCfg:
    """The commands/targets given to the robot."""
    # this takes the commands from the velocity_command.py that I wrote.
    # It automatically inherits the -0.5 to 0.5 ranges from the velocity_command_cfg.py file
    base_velocity = UniformVelocityCommandCfg(
        # Resamples every 10 physics seconds
        resampling_time_range=(10.0, 10.0) 
    )

@configclass
class EventsCfg:
    """Randomizations and Resets."""
    # We can leave this completely blank for now (just pass). 
    # agxcave automatically handles resetting the robot to its default 
    # joint positions when a termination is triggered!
    pass

@configclass
class RewardsCfg:
    """How the robot scores points."""
    
    # ---------------------------------------------------------
    # Tracking Rewards (Your Original)
    # ---------------------------------------------------------
    tracking_lin_vel = RewardTermCfg(
        func=humanoid_mdp.tracking_lin_vel,
        weight=1.2,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
            "sigma": 0.25
        }
    )
    
    tracking_ang_vel = RewardTermCfg(
        func=humanoid_mdp.tracking_ang_vel,
        weight=1.2, 
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
            "sigma": 0.25
        }
    )
    
    base_height_tracking = RewardTermCfg(
        func=humanoid_mdp.base_height_tracking,
        weight=0.2,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
            "target_height": 1.05,
            "max_lin_vel": 2.0,
            "gamma_tb": 0.05,
            "beta_tb": 100.0,
        }
    )

    # ---------------------------------------------------------
    # Posture and Smoothness Penalties (Your Original)
    # ---------------------------------------------------------
    postural_stability = RewardTermCfg(
        func=humanoid_mdp.postural_stability,
        weight=0.5, 
        params={
            "robot_cfg": SceneEntityCfg("robot")
        }
    )
    
    action_rate = RewardTermCfg(
        func=humanoid_mdp.action_rate,
        weight=-0.01 
    )

    # ---------------------------------------------------------
    # Gait and Foot Contact Rewards (Your Original)
    # ---------------------------------------------------------
    feet_air_time = RewardTermCfg(
        func=humanoid_mdp.feet_air_time, 
        weight=1.0, 
        params={
            "robot_cfg": SceneEntityCfg("robot"),
        }
    )
    
    feet_clearance = RewardTermCfg(
        func=humanoid_mdp.feet_clearance,
        weight=1.0,  # Matches Omar exactly
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
            "max_lin_vel": 2.0
        }
    )

    contact_strikes = RewardTermCfg(
        func=humanoid_mdp.contact,
        weight=1.2, 
        params={
            "robot_cfg": SceneEntityCfg("robot"),
        }
    )
    
    limb_synchronization = RewardTermCfg(
        func=humanoid_mdp.limb_synchronization,
        weight=1.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "sigma": 0.25
        }
    )

    # ---------------------------------------------------------
    # Rest Pose and Velocity Penalties (Your Original)
    # ---------------------------------------------------------
    lower_rest_pose = RewardTermCfg(
        func=humanoid_mdp.rest_pose_penalty,
        weight=-2.0, 
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "joint_names": [
                "left_hip_yaw_joint", "left_hip_roll_joint", 
                "right_hip_yaw_joint", "right_hip_roll_joint"
            ]
        }
    )
    
    upper_rest_pose = RewardTermCfg(
        func=humanoid_mdp.rest_pose_penalty,
        weight=-2.0, 
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "joint_names": [
                "left_shoulder_yaw_joint", "left_shoulder_roll_joint",
                "right_shoulder_yaw_joint", "right_shoulder_roll_joint"
            ]
        }
    )
    
    torso_rest_pose = RewardTermCfg(
        func=humanoid_mdp.rest_pose_penalty,
        weight=-2.0, 
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "joint_names": ["torso_joint"]
        }
    )
    
    dof_vel_penalty = RewardTermCfg(
        func=humanoid_mdp.dof_vel_penalty,
        weight=-0.0005 
    )

    # ---------------------------------------------------------
    # NEW: Advanced Posture & Alignment (Added Today)
    # ---------------------------------------------------------
    joint_position_tracking = RewardTermCfg(
        func=humanoid_mdp.joint_position_tracking, 
        weight=1.6,
        params={"ref_p": HumanoidCfg.joint_positions} 
    )
    
    rest_alignment = RewardTermCfg(
        func=humanoid_mdp.rest_alignment, 
        weight=0.5,
        params={
            "align_joint_names": [
                "left_hip_yaw_joint", "left_hip_roll_joint", 
                "right_hip_yaw_joint", "right_hip_roll_joint"
            ],
            "ref_p": HumanoidCfg.joint_positions
        }
    )
    
    orientation = RewardTermCfg(
        func=humanoid_mdp.orientation,
        weight=-1.0,
        params={"robot_cfg": SceneEntityCfg("robot")}
    )

    # ---------------------------------------------------------
    # NEW: Dynamics & Penalties
    # ---------------------------------------------------------
    collision = RewardTermCfg(
        func=humanoid_mdp.collision, 
        weight=-1.0,
        params={"penalize_body_names": ["hip", "knee", "torso"]}
    )
    
    dof_acc = RewardTermCfg(
        func=humanoid_mdp.dof_acc, 
        weight=-1e-7
    )
    
    angular_momentum_regularization = RewardTermCfg(
        func=humanoid_mdp.angular_momentum_regularization, 
        weight=0.05
    )

    # ---------------------------------------------------------
    # NEW: True Physics Torques (Using joint_interface.efforts)
    # ---------------------------------------------------------
    torques = RewardTermCfg(
        func=humanoid_mdp.torques, 
        weight=-0.00001
    )
    
    # Note that Omar forgot to add a weight in his h1_config.py so this reward was never used
    # I am also keeping this at 0 for the moment.
    torque_limits = RewardTermCfg(
        func=humanoid_mdp.torque_limits, 
        weight=0.0,
        params={
            "soft_ratio": 1.0
        }
    )

@configclass
class TerminationsCfg:
    """When the episode ends."""
    
    # 1. Base height threshold (Fallen)
    base_height = TerminationTermCfg(
        func=humanoid_terms.base_height,
        time_out=False,
        params={"robot_cfg": SceneEntityCfg("robot"), "limit": 0.9}
    )
    
    # 2. Time out (Max steps)
    max_steps = TerminationTermCfg(
        func=humanoid_terms.time_out,
        time_out=True,
        # Omar's max_episode_steps = 5000. 
        # Since decimation is 10, that's 500 policy steps.
        params={"limit": 5000} 
    )


@configclass
class CurriculumCfg:
    """How the difficulty scales up over time."""
    
    # Matches Omar's velocity expansion logic
    velocity_progression = CurriculumTermCfg(
        func=humanoid_curriculums.walking_curriculum
    )

@configclass
class LocomotionEnvCfg(ManagerBasedEnvCfg):
    """THE MASTER MANIFEST: Ties all configurations together."""
    
    # Simulation physics loop timing (Matches Omar's 500Hz sim / 50Hz control)
    sim: SimulationCfg = SimulationCfg(dt=0.002, headless=False)
    decimation: int = 10
    
    # Inject all the manager classes
    scene: SceneCfg = SceneCfg()
    actions: ActionCfg = ActionCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculums: CurriculumCfg = CurriculumCfg()
    commands: CommandsCfg = CommandsCfg()