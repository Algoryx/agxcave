from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs import mdp as core_mdp

from agxcave.agxtasks.humanoid.locomotion.legged_gym.mdp import observations as obs
from agxcave.agxenvs.assets.unitree.unitree import (
    UNITREE_H1_CFG,
    UNITREE_H1_JOINT_NAMES,
    UNITREE_H1_JOINT_POSITIONS,
)
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.managers.manager_term_cfg import RewardTermCfg

from agxcave.agxtasks.humanoid.locomotion.legged_gym.mdp.actions.humanoid_action_cfg import (
    HumanoidJointPositionActionCfg,
)
from agxcave.agxtasks.humanoid.locomotion.legged_gym.mdp.commands.velocity_command_cfg import UniformVelocityCommandCfg
from agxcave.agxtasks.humanoid.locomotion.legged_gym.mdp import rewards
from agxcave.agxenvs.managers import TerminationTermCfg, CurriculumTermCfg, EventTermCfg
from agxcave.agxtasks.humanoid.locomotion.legged_gym.mdp import terminations
from agxcave.agxtasks.humanoid.locomotion.legged_gym.mdp import curriculums
from agxcave.agxtasks.humanoid.locomotion.legged_gym.mdp import events

from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    TerrainMaterialRef,
)
from agxcave.agxenvs.terrains.artificial_terrains_cfg import AndFlatInCenterCfg, AndSetDifficulty, ExplicitFunctionCfg, LoadOrGenerateAndSetSlopeCfg
from agxcave.agxenvs.terrains.terrain_model_cfg import RigidTerrainCfg
from agxcave.agxenvs.sensors import HeightScannerCfg


@configclass
class SceneCfg(InteractiveSceneCfg):
    """The objects that physically exist in the simulation."""

    viewer = ViewerCfg(
        eye=(3.0, 3.0, 3.0),
        center=(0.0, 0.0, 1.0),
        up=(0.0, 0.0, 1.0),
    )
    # A simple scene decorator to set background color and disable shadows for better visibility.
    scene_decorator = SceneDecoratorCfg(
        background_colour=(0.58, 0.74, 0.92, 1.0),  # soft sky blue
        enable_logo=False,
        enable_shadows=False,
    )

    # Spawn the robot
    robot = UNITREE_H1_CFG

    terrain = None

    # Use a rigid floor instead of AGX terrain/soil to keep humanoid foot contacts stable.
    ground = BoxRigidBodyCfg(
        name="ground",
        size=(50.0, 50.0, 0.1),
        motion_control="static",
        material_name="UnitreeH1.FloorMaterial",
        color=(0.88, 0.74, 0.46),
        texture_file="agxcave/agxenvs/assets/textures/grid_floor.png",
        texture_scale=(50.0, 50.0),
        init_state=BoxRigidBodyCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
    )

    foot_ground_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name="UnitreeH1.FootMaterial"),
        entity2=AssetMaterialRef(asset_name="ground", material_name="UnitreeH1.FloorMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            damping=0.075,
            youngs_modulus=2.0e8,
            restitution=0.0,
            tangential_restitution=0.0,
            friction_coefficient=0.6,
            surface_viscosity=1.0e-5,
            use_contact_area_approach=False,
            impact_compliance=0.0,
        ),
    )

    # Rigid uneven terrain experiment setup. Uncomment this block and comment out the
    # flat ground + foot_ground_cm block above to reproduce the uneven terrain tests.

    # terrain = RigidTerrainCfg(
    #     name="UnitreeH1.RigidSmoothDifficultyRampTerrain",
    #     material_name="UnitreeH1.FloorMaterial",
    #     num_elements_x=401,
    #     num_elements_y=401,
    #     element_size=0.075,
    #     color=(0.58, 0.52, 0.42),
    #     artificial_terrains_cfg=ExplicitFunctionCfg(
    #         function=(
    #             "(np.clip((np.sqrt(x**2+y**2)-1.0)/7.0, 0, 1))"
    #             "*(0.08*np.sin(2*np.pi*x/2.5) + 0.06*np.sin(2*np.pi*y/2.0))"
    #         )
    #     ),
    # )
    #
    # terrain_height_scanner = HeightScannerCfg(
    #     height_field_geometry_name="UnitreeH1.RigidSmoothDifficultyRampTerrain",
    #     origin_type="body",
    #     origin_name=f"{UNITREE_H1_CFG.model_name}.{UNITREE_H1_CFG.reference_body_name}",
    #     size=(0.0, 0.0),
    #     shape=(1, 1),
    #     update_terrain_heights_every="reset",
    #     bounds_error=False,
    #     fill_value=None,
    # )
    #
    # foot_ground_cm = ContactMaterialCfg(
    #     entity1=AssetMaterialRef(asset_name="robot", material_name="UnitreeH1.FootMaterial"),
    #     entity2=TerrainMaterialRef(variant="terrain"),
    #     mode="create",
    #     parameters=ContactMaterialParametersCfg(
    #         damping=0.075,
    #         youngs_modulus=2.0e8,
    #         restitution=0.0,
    #         tangential_restitution=0.0,
    #         friction_coefficient=0.6,
    #         surface_viscosity=1.0e-5,
    #         use_contact_area_approach=False,
    #         impact_compliance=0.0,
    #     ),
    # )


@configclass
class ActionCfg:
    """How the neural network controls the robot."""

    joint_pos = HumanoidJointPositionActionCfg(
        asset_name="robot",
        joint_names=UNITREE_H1_JOINT_NAMES,
        action_bounds=(-5.0, 5.0),
        # This scales the raw action output from the policy before it's applied to the robot.
        scale=0.25,
        ref_p=UNITREE_H1_JOINT_POSITIONS,
        # Safety clamp on the processed joint target offsets after scaling.
        # This does not define the raw policy action space.
        clip={j: (-10.0, 10.0) for j in UNITREE_H1_JOINT_NAMES},
    )


@configclass
class ObservationsCfg:
    """What the neural network is allowed to 'see'."""

    @configclass
    class WalkPolicyCfg(ObservationGroupCfg):
        base_lin_vel = ObservationTermCfg(
            func=obs.base_lin_vel,
            params={"robot_cfg": SceneEntityCfg(name="robot")},
        )
        base_ang_vel = ObservationTermCfg(
            func=obs.base_ang_vel,
            params={"robot_cfg": SceneEntityCfg(name="robot")},
        )
        commands = ObservationTermCfg(
            func=obs.scaled_commands,
            params={"command_name": "base_velocity"},
        )

        projected_gravity = ObservationTermCfg(
            func=obs.projected_gravity, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        dof_pos_rel = ObservationTermCfg(
            func=obs.joint_pos_rel,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
                "joint_names": UNITREE_H1_JOINT_NAMES,
                "ref_p": UNITREE_H1_JOINT_POSITIONS,
            },
        )
        dof_vel = ObservationTermCfg(
            func=obs.scaled_joint_velocities,
            params={
                "asset_cfg": core_mdp.SceneEntityCfg(name="robot"),
                "joint_names": UNITREE_H1_JOINT_NAMES,
            },
        )
        last_actions = ObservationTermCfg(func=core_mdp.last_action)
        sin_cos_phase = ObservationTermCfg(
            func=obs.gait_phase,
        )
        stance_mask = ObservationTermCfg(
            func=obs.stance_mask,
        )
        foot_contact = ObservationTermCfg(func=obs.foot_contact)

    # Instantiate the policy observation group
    policy: WalkPolicyCfg = WalkPolicyCfg()


@configclass
class CommandsCfg:
    """The commands/targets given to the robot."""

    base_velocity = UniformVelocityCommandCfg(
        # Resamples every 10 physics seconds
        resampling_time_range=(10.0, 10.0),
        curriculum=True,
    )


@configclass
class EventsCfg:
    """Randomization and reset-time task state."""

    reset_gait_phase = EventTermCfg(
        func=events.reset_gait_phase,
        mode="reset",
        params={"base_cycle_time": 0.64},
    )


@configclass
class RewardsCfg:
    """How the robot scores points."""

    # ---------------------------------------------------------
    # Tracking Rewards
    # ---------------------------------------------------------
    tracking_lin_vel_x = RewardTermCfg(
        func=rewards.tracking_lin_vel_x,
        weight=1.4,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
            "sigma": 0.25,
        },
    )

    # Extra high-speed forward tracking reward, gated by lateral tracking to avoid sideways drift.
    tracking_lin_vel_x_high_speed = RewardTermCfg(
        func=rewards.tracking_lin_vel_x_high_speed,
        weight=0.4,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
            "x_sigma": 0.25,
            "y_gate_sigma": 0.20,
            "min_speed": 1.0,
            "max_speed": 2.0,
        },
    )

    tracking_lin_vel_y = RewardTermCfg(
        func=rewards.tracking_lin_vel_y,
        weight=1.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
            "sigma": 0.05,
        },
    )

    tracking_ang_vel = RewardTermCfg(
        func=rewards.tracking_ang_vel,
        weight=2.5,
        params={"robot_cfg": SceneEntityCfg("robot"), "command_name": "base_velocity", "sigma": 0.10},
    )

    base_height_tracking = RewardTermCfg(
        func=rewards.base_height_tracking,
        weight=0.2,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "command_name": "base_velocity",
            "target_height": 1.05,
            "max_lin_vel": 2.0,
            "gamma_tb": 0.05,
            "beta_tb": 100.0,
        },
    )

    # ---------------------------------------------------------
    # Posture and Smoothness Penalties
    # ---------------------------------------------------------
    postural_stability = RewardTermCfg(
        func=rewards.postural_stability, weight=0.5, params={"robot_cfg": SceneEntityCfg("robot")}
    )

    action_rate = RewardTermCfg(func=rewards.action_rate, weight=-0.01)

    # ---------------------------------------------------------
    # Gait and Foot Contact Rewards
    # ---------------------------------------------------------
    feet_air_time = RewardTermCfg(
        func=rewards.feet_air_time,
        weight=1.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
        },
    )

    feet_clearance = RewardTermCfg(
        func=rewards.feet_clearance,
        weight=1.0,
        params={"robot_cfg": SceneEntityCfg("robot"), "command_name": "base_velocity", "max_lin_vel": 2.0},
    )

    contact_strikes = RewardTermCfg(
        func=rewards.contact,
        weight=1.2,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
        },
    )

    limb_synchronization = RewardTermCfg(
        func=rewards.limb_synchronization, weight=1.0, params={"robot_cfg": SceneEntityCfg("robot"), "sigma": 0.25}
    )

    # ---------------------------------------------------------
    # Rest Pose and Velocity Penalties
    # ---------------------------------------------------------
    lower_rest_pose = RewardTermCfg(
        func=rewards.rest_pose_penalty,
        weight=-2.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "joint_names": [
                "unitreeH1.left_hip_yaw_joint",
                "unitreeH1.left_hip_roll_joint",
                "unitreeH1.right_hip_yaw_joint",
                "unitreeH1.right_hip_roll_joint",
            ],
        },
    )

    upper_rest_pose = RewardTermCfg(
        func=rewards.rest_pose_penalty,
        weight=-2.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "joint_names": [
                "unitreeH1.left_shoulder_yaw_joint",
                "unitreeH1.left_shoulder_roll_joint",
                "unitreeH1.right_shoulder_yaw_joint",
                "unitreeH1.right_shoulder_roll_joint",
            ],
        },
    )

    torso_rest_pose = RewardTermCfg(
        func=rewards.rest_pose_penalty,
        weight=-2.0,
        params={"robot_cfg": SceneEntityCfg("robot"), "joint_names": ["unitreeH1.torso_joint"]},
    )

    dof_vel_penalty = RewardTermCfg(func=rewards.dof_vel_penalty, weight=-0.0005)

    # ---------------------------------------------------------
    # Advanced Posture & Alignment
    # ---------------------------------------------------------
    joint_position_tracking = RewardTermCfg(
        func=rewards.joint_position_tracking, weight=1.6, params={"ref_p": UNITREE_H1_JOINT_POSITIONS}
    )

    rest_alignment = RewardTermCfg(
        func=rewards.rest_alignment,
        weight=0.5,
        params={
            "align_joint_names": [
                "unitreeH1.left_hip_yaw_joint",
                "unitreeH1.left_hip_roll_joint",
                "unitreeH1.right_hip_yaw_joint",
                "unitreeH1.right_hip_roll_joint",
            ],
            "ref_p": UNITREE_H1_JOINT_POSITIONS,
        },
    )

    orientation = RewardTermCfg(func=rewards.orientation, weight=-1.0, params={"robot_cfg": SceneEntityCfg("robot")})

    # ---------------------------------------------------------
    # Dynamics & Penalties
    # ---------------------------------------------------------
    collision = RewardTermCfg(
        func=rewards.collision, weight=-1.0, params={"penalize_body_names": ["hip", "knee", "torso"]}
    )

    dof_acc = RewardTermCfg(func=rewards.dof_acc, weight=-1e-7)

    angular_momentum_regularization = RewardTermCfg(func=rewards.angular_momentum_regularization, weight=0.05)

    # ---------------------------------------------------------
    # True Physics Torques (Using joint_interface.efforts)
    # ---------------------------------------------------------
    torques = RewardTermCfg(func=rewards.torques, weight=-0.00001)

    # Disabled for training; kept as an example soft penalty for torque-limit violations.
    torque_limits = RewardTermCfg(func=rewards.torque_limits, weight=0.0, params={"soft_ratio": 1.0})


@configclass
class TerminationsCfg:
    """When the episode ends."""

    # 1. Base height threshold (Fallen)
    base_height = TerminationTermCfg(
        func=terminations.base_height,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "height_scanner_cfg": None,
            "limit": 0.6,
        },
    )
    # For rigid uneven terrain tests, set height_scanner_cfg=SceneEntityCfg("terrain_height_scanner").

    # 2. Time out (Max steps)
    max_steps = TerminationTermCfg(func=terminations.time_out, time_out=True, params={"limit": 2000})


@configclass
class CurriculumCfg:
    """Velocity progression: How the difficulty scales up over time."""

    # Short key keeps TensorBoard stdout logging from truncating curriculum names.
    vel_prog = CurriculumTermCfg(func=curriculums.walking_curriculum)


@configclass
class LocomotionEnvCfg(ManagerBasedEnvCfg):
    """Ties all configurations together."""

    # Simulation physics loop timing (500Hz sim / 50Hz control)
    sim: SimulationCfg = SimulationCfg(dt=0.002, headless=False, render_interval=1)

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
