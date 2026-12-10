from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxtasks.excavator.scene_cfg import ExcavatorSceneCfg
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers import CurriculumTermCfg
from agxcave.agxtasks.excavator.mdp.actions.excavator_action_cfg import (
    ExcavatorJointVelocityActionCfg,
)
from agxcave.agxenvs.mdp import UniformPositionCommandCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.terrains import DeformableTerrainCfg, HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import FlatCfg, AndMountainsInHorizonCfg
from agxcave.agxenvs.scene import ResetRelaxationCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.sensors import IdealIMUCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    BUCKET_TERRAIN_CFG,
    KOMATSU_EXCAVATOR_CFG,
    TRACK_TERRAIN_CFG,
    bucket_edge_frame_name,
)
from agxcave.agxtasks.excavator import mdp


# ─────────────────────────────────────────────────────────────────────────────
# Scene
# ─────────────────────────────────────────────────────────────────────────────


@configclass
class SceneCfg(ExcavatorSceneCfg):
    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )

    robot = KOMATSU_EXCAVATOR_CFG
    imu = IdealIMUCfg(attachment_frame_name=robot.plx_cfg.get_full_name("Body.B1_ObserverBase"))
    reset_relaxation = ResetRelaxationCfg(max_steps=60, fail_on_unstable=False)

    # Flat work area with low hills at the terrain perimeter.
    terrain = DeformableTerrainCfg(
        heightfield=HeightfieldGeneratorCfg(recipe=FlatCfg() + AndMountainsInHorizonCfg(width=28, height_scale=0.4)),
        visual_texture_scale=(8.0, 8.0),
        terrain_material="sand_1",
        render_heights=False,
        render_compaction=False,
    )

    # Minimal contact materials (no stone).
    bucket_terrain_cm = BUCKET_TERRAIN_CFG
    track_terrain_cm = TRACK_TERRAIN_CFG


# ─────────────────────────────────────────────────────────────────────────────
# Actions  (4-DoF: boom, arm, bucket_curl, cabin slew)
# ─────────────────────────────────────────────────────────────────────────────


@configclass
class ActionCfg(ConfigBase):
    joint_actions = ExcavatorJointVelocityActionCfg(
        asset_name="robot",
        joint_names=(
            "boom_left_hinge_joint",
            "arm_hinge_joint",
            "bucket_curl_hinge_joint",
            "slew_hinge_joint",
        ),
        scale={
            "boom_left_hinge_joint": 0.1,
            "arm_hinge_joint": 0.1,
            "bucket_curl_hinge_joint": 0.1,
            "slew_hinge_joint": 0.15,
        },
        clip={
            "boom_left_hinge_joint": (-0.5, 0.5),
            "arm_hinge_joint": (-0.5, 0.5),
            "slew_hinge_joint": (-0.5, 0.5),
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Observations
# ─────────────────────────────────────────────────────────────────────────────


@configclass
class ObservationsCfg(ConfigBase):
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_positions = ObservationTermCfg(
            func=mdp.robot_joint_positions,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": (
                    "boom_left_hinge_joint",
                    "arm_hinge_joint",
                    "bucket_curl_hinge_joint",
                    "slew_hinge_joint",
                ),
            },
        )
        joint_velocities = ObservationTermCfg(
            func=mdp.robot_joint_velocities,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": (
                    "boom_left_hinge_joint",
                    "arm_hinge_joint",
                    "bucket_curl_hinge_joint",
                    "slew_hinge_joint",
                ),
            },
        )
        # EE position in cabin frame (3-D)
        ee_position_c = ObservationTermCfg(
            func=mdp.ee_lin_pos_c,
            params={"robot_cfg": SceneEntityCfg(name="robot")},
        )
        # EE velocity in cabin frame (3-D)
        ee_velocity_c = ObservationTermCfg(
            func=mdp.ee_lin_vel_c,
            params={"robot_cfg": SceneEntityCfg(name="robot")},
        )
        # EE-to-target vector in cabin frame (3-D)
        ee_to_target = ObservationTermCfg(
            func=mdp.ee_to_target_c,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
                "command_name": "ee_pose",
            },
        )
        last_action = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


# ─────────────────────────────────────────────────────────────────────────────
# Rewards  (inspired by IsaacLab reach_env_cfg)
# ─────────────────────────────────────────────────────────────────────────────


@configclass
class RewardsCfg(ConfigBase):
    # Coarse tracking: raw L2 distance with negative weight — always penalises distance.
    # Being far is bad; being at the goal gives 0 penalty (not a bonus that fades to 0).
    ee_position_tracking = RewardTermCfg(
        func=mdp.ee_position_error,
        weight=-0.2,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "command_name": "ee_pose",
        },
    )
    # Fine-grained tracking: exp(-dist / 0.1) — positive bonus only when very close.
    ee_position_tracking_fine = RewardTermCfg(
        func=mdp.ee_position_tracking_fine_reward,
        weight=0.1,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "command_name": "ee_pose",
            "std": 0.1,
        },
    )
    # Penalise jerky control (mirrors IsaacLab's action_rate penalty)
    smooth_movement = RewardTermCfg(
        func=mdp.action_rate_l2,
        weight=-0.01,
        params={},
    )
    # Penalise high joint-effort (energy cost)
    energy_regularization = RewardTermCfg(
        func=mdp.energy_regularization_penalty,
        weight=-0.001,
        params={"robot_cfg": SceneEntityCfg("robot")},
    )
    # Desired bucket curl orientation (fixed config value, not a command)
    bucket_curl = RewardTermCfg(
        func=mdp.bucket_curl_reward,
        weight=0.1,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "desired_curl": -0.27,
            "std": 0.1,
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Terminations
# ─────────────────────────────────────────────────────────────────────────────


@configclass
class TerminationsCfg(ConfigBase):
    # Episode timeout (truncation) — 1000 steps, 3 goals per episode
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 1000},
    )
    # Safety: bucket must not go underground
    too_deep = TerminationTermCfg(
        func=mdp.too_deep_termination,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "depth_threshold": -0.5,
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Commands & Events
# ─────────────────────────────────────────────────────────────────────────────


@configclass
class CommandsCfg(ConfigBase):
    # 1000 steps at 60Hz → ~16.67s; resample every ~5.56s → 3 goals per episode
    ee_pose = UniformPositionCommandCfg(
        frame_name=bucket_edge_frame_name(KOMATSU_EXCAVATOR_CFG),
        position_range={"x": (-2.0, 2.0), "y": (2.0, 6.0), "z": (0.3, 3.5)},
        resampling_time_range=(1000 / 60.0 / 3, 1000 / 60.0 / 3),
        reached_threshold=0.2,
        debug_vis=True,
    )


@configclass
class EventsCfg(ConfigBase):
    randomize_joints = EventTermCfg(
        func=mdp.reset_joints_from_range,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name="robot"),
            "position_range": {
                "boom_left_hinge_joint": (0.6, 0.6),
                "boom_right_hinge_joint": (0.6, 0.6),
                "arm_hinge_joint": (-1.0, -1.8),
                "bucket_curl_hinge_joint": (-0.6, -0.45),
                "bucket_left_tilt_prismatic_joint": (0, 0),
                "bucket_right_tilt_prismatic_joint": (0, 0),
                "bucket_rot_hinge_joint": (0, 0),
                "slew_hinge_joint": (-0.3, 0.3),
            },
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Curriculum
# ─────────────────────────────────────────────────────────────────────────────


@configclass
class CurriculumCfg(ConfigBase):
    # Gradually tighten the smooth-movement penalty (mirrors IsaacLab's action-rate curriculum)
    action_smoothness_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "smooth_movement",
            "weight": -0.1,
            "num_steps": 100_000,
        },
    )
    # Gradually tighten the energy penalty
    energy_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "energy_regularization",
            "weight": -0.01,
            "num_steps": 150_000,
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main env config (4-DoF: boom, arm, bucket_curl, slew — 3D reaching)
# ─────────────────────────────────────────────────────────────────────────────


@configclass
class ExcavatorReachEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: SceneCfg = SceneCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    commands: CommandsCfg = CommandsCfg()
    curriculums: CurriculumCfg | None = CurriculumCfg()
    decimation: int = 4


# ─────────────────────────────────────────────────────────────────────────────
# Easy variant: 3-DoF (boom, arm, bucket_curl) — 2D reaching in the arm plane
# ─────────────────────────────────────────────────────────────────────────────


@configclass
class ActionEasyCfg(ConfigBase):
    """3-DoF action space: boom + arm + bucket_curl (no cabin rotation)."""

    joint_actions = ExcavatorJointVelocityActionCfg(
        asset_name="robot",
        joint_names=("boom_left_hinge_joint", "arm_hinge_joint", "bucket_curl_hinge_joint"),
        scale={
            "boom_left_hinge_joint": 0.1,
            "arm_hinge_joint": 0.1,
            "bucket_curl_hinge_joint": 0.1,
        },
        clip={"boom_left_hinge_joint": (-0.5, 0.5), "arm_hinge_joint": (-0.5, 0.5)},
    )


@configclass
class ObservationsEasyCfg(ConfigBase):
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_positions = ObservationTermCfg(
            func=mdp.robot_joint_positions,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": (
                    "boom_left_hinge_joint",
                    "arm_hinge_joint",
                    "bucket_curl_hinge_joint",
                ),
            },
        )
        joint_velocities = ObservationTermCfg(
            func=mdp.robot_joint_velocities,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": (
                    "boom_left_hinge_joint",
                    "arm_hinge_joint",
                    "bucket_curl_hinge_joint",
                ),
            },
        )
        ee_position_c = ObservationTermCfg(
            func=mdp.ee_lin_pos_c,
            params={"robot_cfg": SceneEntityCfg(name="robot")},
        )
        ee_velocity_c = ObservationTermCfg(
            func=mdp.ee_lin_vel_c,
            params={"robot_cfg": SceneEntityCfg(name="robot")},
        )
        ee_to_target = ObservationTermCfg(
            func=mdp.ee_to_target_c,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
                "command_name": "ee_pose",
            },
        )
        last_action = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class ExcavatorReachEasyEnvCfg(ExcavatorReachEnvCfg):
    """
    Easy (2D) variant:
      - 3-DoF (boom, arm, bucket_curl) — no cabin rotation, reaching in the arm plane
      - Narrow X target range (targets stay in front of the arm)
      - 600-step episodes with 200-step goal resampling
      - No curriculum
    """

    actions: ActionEasyCfg = ActionEasyCfg()
    observations: ObservationsEasyCfg = ObservationsEasyCfg()

    def __post_init__(self):
        super().__post_init__()

        self.terminations.max_steps.params["limit"] = 600
        self.commands.ee_pose.resampling_time_range = (200 / 60, 200 / 60)

        self.curriculums = None

        self.commands.ee_pose.position_range = {
            "x": (-0.1, 0.1),
            "y": (3.0, 5.0),
            "z": (0.5, 2.5),
        }

        self.commands.ee_pose.reached_threshold = 0.3

        # No slew randomization for the 2D variant
        self.events.randomize_joints.params["position_range"] = {
            "boom_left_hinge_joint": (0.6, 0.6),
            "boom_right_hinge_joint": (0.6, 0.6),
            "arm_hinge_joint": (-1.0, -1.8),
            "bucket_curl_hinge_joint": (-0.6, -0.45),
            "bucket_left_tilt_prismatic_joint": (0, 0),
            "bucket_right_tilt_prismatic_joint": (0, 0),
            "bucket_rot_hinge_joint": (0, 0),
            "slew_hinge_joint": (0, 0),
        }
