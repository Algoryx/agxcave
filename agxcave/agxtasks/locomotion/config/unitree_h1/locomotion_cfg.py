from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs import mdp as core_mdp
from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import (
    UNITREE_H1_BODY_NAMES,
    UNITREE_H1_CFG,
    UNITREE_H1_JOINT_NAMES,
    UNITREE_H1_JOINT_POSITIONS,
)
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.managers import (
    CurriculumTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.managers.manager_term_cfg import RewardTermCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import JointPositionActionCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    TerrainMaterialRef,
)
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.sensors import ContactSensorCfg, HeightScannerCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.terrains.terrain_model_cfg import RigidTerrainCfg
from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.locomotion.mdp import curriculums, rewards
from agxcave.agxtasks.locomotion.mdp import observations as obs
from agxcave.agxtasks.locomotion.mdp.commands.velocity_command_cfg import UniformVelocityCommandCfg

UNITREE_H1_MODEL_NAME = UNITREE_H1_CFG.plx_cfg.get_full_model_name()


@configclass
class SceneCfg(InteractiveSceneCfg):
    """The objects that physically exist in the simulation."""

    viewer = ViewerCfg(
        camera_mode="orbit",
        origin_type="body",
        origin_name=f"{UNITREE_H1_MODEL_NAME}.{UNITREE_H1_CFG.reference_body_name}",
        eye=(-3.5, -2.5, 1.5),
        center=(0.0, 0.0, 0.0),
        up=(0.0, 0.0, 1.0),
    )
    # Neutral surroundings and contact shadows make foot placement easier to see.
    scene_decorator = SceneDecoratorCfg(
        background_colour=(0.72, 0.78, 0.84, 1.0),
        enable_logo=False,
        enable_shadows=True,
    )

    # Spawn the robot
    robot = UNITREE_H1_CFG

    terrain = RigidTerrainCfg(
        name="UnitreeH1.RigidTerrain",
        material_name="UnitreeH1.FloorMaterial",
        num_elements_x=201,
        num_elements_y=201,
        element_size=0.2,
        color=(0.62, 0.65, 0.68),
        # Grid image supplied by AGX; repeat it to provide ground-motion cues.
        texture="textures/grid.png",
        texture_scale=(30.0, 30.0),
    )

    terrain_height_scanner = HeightScannerCfg(
        height_field_geometry_name="UnitreeH1.RigidTerrain",
        origin_type="body",
        origin_name=f"{UNITREE_H1_MODEL_NAME}.{UNITREE_H1_CFG.reference_body_name}",
        size=(0.0, 0.0),
        shape=(1, 1),
        update_terrain_heights_every="reset",
        bounds_error=False,
    )

    contact_sensor = ContactSensorCfg(
        model_name=UNITREE_H1_MODEL_NAME,
        body_names=UNITREE_H1_BODY_NAMES,
    )

    foot_ground_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name="UnitreeH1.FootMaterial"),
        entity2=TerrainMaterialRef(variant="terrain"),
        parameters=ContactMaterialParametersCfg(
            # Steps to settle; equals the former 0.075 s contact damping at dt=0.002.
            attenuation=37.5,
            youngs_modulus=2.0e8,
            restitution=0.0,
            tangential_restitution=0.0,
            friction_coefficient=0.6,
            friction_compliance=1.0e-5,
            use_contact_area_approach=False,
            impact_compliance=0.0,
        ),
    )


@configclass
class ActionCfg:
    """How the neural network controls the robot."""

    joint_pos = JointPositionActionCfg(
        asset_name="robot",
        joint_names=UNITREE_H1_JOINT_NAMES,
        action_bounds=(-5.0, 5.0),
        # This scales the raw action output from the policy before it's applied to the robot.
        scale=0.25,
        offset=UNITREE_H1_JOINT_POSITIONS,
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
            func=core_mdp.base_lin_vel,
            params={"robot_cfg": SceneEntityCfg(name="robot"), "scale": 2.0},
        )
        base_ang_vel = ObservationTermCfg(
            func=core_mdp.base_ang_vel,
            params={"robot_cfg": SceneEntityCfg(name="robot"), "scale": 0.25},
        )
        commands = ObservationTermCfg(
            func=obs.scaled_commands,
            params={"command_name": "base_velocity"},
        )

        projected_gravity = ObservationTermCfg(
            func=core_mdp.projected_gravity, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        dof_pos_rel = ObservationTermCfg(
            func=core_mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": UNITREE_H1_JOINT_NAMES,
            },
        )
        dof_vel = ObservationTermCfg(
            func=obs.scaled_joint_velocities,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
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
                "left_hip_yaw_joint",
                "left_hip_roll_joint",
                "right_hip_yaw_joint",
                "right_hip_roll_joint",
            ],
        },
    )

    upper_rest_pose = RewardTermCfg(
        func=rewards.rest_pose_penalty,
        weight=-2.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "joint_names": [
                "left_shoulder_yaw_joint",
                "left_shoulder_roll_joint",
                "right_shoulder_yaw_joint",
                "right_shoulder_roll_joint",
            ],
        },
    )

    torso_rest_pose = RewardTermCfg(
        func=rewards.rest_pose_penalty,
        weight=-2.0,
        params={"robot_cfg": SceneEntityCfg("robot"), "joint_names": ["torso_joint"]},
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
                "left_hip_yaw_joint",
                "left_hip_roll_joint",
                "right_hip_yaw_joint",
                "right_hip_roll_joint",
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


@configclass
class TerminationsCfg:
    """When the episode ends."""

    # 1. Base height threshold (Fallen)
    base_height = TerminationTermCfg(
        func=core_mdp.base_height,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "height_scanner_cfg": SceneEntityCfg("terrain_height_scanner"),
            "limit": 0.6,
        },
    )
    # 2. Time out (Max steps)
    max_steps = TerminationTermCfg(func=core_mdp.time_out, time_out=True, params={"limit": 2000})


@configclass
class CurriculumCfg:
    """Velocity progression: How the difficulty scales up over time."""

    # Short key keeps TensorBoard stdout logging from truncating curriculum names.
    vel_prog = CurriculumTermCfg(func=curriculums.WalkingCurriculum, params={"initial_cycle_time": 0.64})


@configclass
class LocomotionEnvCfg(ManagerBasedEnvCfg):
    """Ties all configurations together."""

    # Simulation physics loop timing (500Hz sim / 50Hz control)
    sim: SimulationCfg = SimulationCfg(dt=0.002, headless=False, render_interval=10)

    decimation: int = 10

    # Inject all the manager classes
    scene: SceneCfg = SceneCfg()
    actions: ActionCfg = ActionCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculums: CurriculumCfg = CurriculumCfg()
    commands: CommandsCfg = CommandsCfg()

    def play_mode(self) -> None:
        """Evaluate at the final gait period and full forward-command range."""
        super().play_mode()
        self.commands.base_velocity.curriculum = False
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 2.0)
        # Retain vel_prog: observations and rewards still need its gait phase.
        self.curriculums.vel_prog.params["initial_cycle_time"] = 0.54872
