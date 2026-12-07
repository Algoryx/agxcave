from pathlib import Path

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.assets import MeshRigidBodyCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    BUCKET_PARTICLE_CFG,
    BUCKET_TERRAIN_CFG,
    HINGE_KOMATSU_EXCAVATOR_CFG,
    TRACK_TERRAIN_CFG,
)
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene import FrameCfg, ResetRelaxationCfg
from agxcave.agxenvs.sensors import IdealIMUCfg
from agxcave.agxenvs.sim import SimulationCfg

# NOTE Use this for an operator view from the cabin
# from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import VIEWER_CABIN_CFG
from agxcave.agxenvs.terrains import DeformableTerrainCfg, HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import AndMountainsInHorizonCfg, FlatCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxtasks.excavator import mdp
from agxcave.agxtasks.excavator.mdp.actions.excavator_action_cfg import (
    ExcavatorJointVelocityActionCfg,
)

from agxcave.agxtasks.excavator.scene_cfg import ExcavatorSceneCfg

from .contact_material_cfg import STONE_PARTICLE_CFG, STONE_TERRAIN_CFG


@configclass
class SceneCfg(ExcavatorSceneCfg):
    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )

    # NOTE Uncomment these to use the cabin view
    # viewer = VIEWER_CABIN_CFG

    robot = HINGE_KOMATSU_EXCAVATOR_CFG
    imu = IdealIMUCfg(attachment_frame_name=robot.plx_cfg.get_full_name("Body.B1_ObserverBase"))
    reset_relaxation = ResetRelaxationCfg(max_steps=60, fail_on_unstable=False)
    terrain = DeformableTerrainCfg(
        heightfield=HeightfieldGeneratorCfg(recipe=FlatCfg() + AndMountainsInHorizonCfg(width=28, height_scale=0.4)),
        visual_texture_scale=(8.0, 8.0),
        terrain_material="sand_1",
        render_heights=False,
        render_compaction=True,
    )
    stone = MeshRigidBodyCfg(
        name="stone",
        mesh_file=Path("convex_stones/convex_rock2.obj"),
        mesh_type="convex",
        scale=(0.0005, 0.0005, 0.0008),
        density=2000.0,
        material_name="StoneMaterial",
        color=(0.3, 0.3, 0.3),  # dark gray
        init_state=MeshRigidBodyCfg.InitialStateCfg(pos=(0.1, 4, 0.5)),
        cm_frame_visual=True,
    )
    bucket_terrain_cm = BUCKET_TERRAIN_CFG
    bucket_particle_cm = BUCKET_PARTICLE_CFG
    track_terrain_cm = TRACK_TERRAIN_CFG
    stone_terrain_cm = STONE_TERRAIN_CFG
    stone_particle_cm = STONE_PARTICLE_CFG
    target = FrameCfg(pos=(0.2, 4.0, 2.0), debug_vis=True)


@configclass
class ActionCfg(ConfigBase):
    joint_actions = ExcavatorJointVelocityActionCfg(
        asset_name="robot",
        joint_names=(
            "boom_left_hinge_joint",
            "arm_hinge_joint",
            "bucket_curl_hinge_joint",
            "bucket_rot_hinge_joint",
            "bucket_left_tilt_prismatic_joint",
        ),
        scale={
            "boom_left_hinge_joint": 0.3,
            "arm_hinge_joint": 0.3,
            "bucket_curl_hinge_joint": 0.8,
            "bucket_rot_hinge_joint": 0.35,
            "bucket_left_tilt_prismatic_joint": 0.1,
        },
        clip={
            "boom_left_hinge_joint": (-0.5, 0.5),
            "arm_hinge_joint": (-0.5, 0.5),
            "bucket_rot_hinge_joint": (-0.9, 0.9),
        },
    )


@configclass
class ObservationsCfg(ConfigBase):
    @configclass
    class RockPolicyCfg(ObservationGroupCfg):
        joint_positions = ObservationTermCfg(
            func=mdp.robot_joint_positions,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": (
                    "boom_left_hinge_joint",
                    "arm_hinge_joint",
                    "bucket_curl_hinge_joint",
                    "bucket_rot_hinge_joint",
                    "bucket_left_tilt_prismatic_joint",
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
                    "bucket_rot_hinge_joint",
                    "bucket_left_tilt_prismatic_joint",
                ),
            },
        )
        normalized_joint_forces = ObservationTermCfg(
            func=mdp.joint_effort_norm,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": (
                    "boom_left_hinge_joint",
                    "boom_right_hinge_joint",
                    "arm_hinge_joint",
                    "bucket_curl_hinge_joint",
                    "bucket_rot_hinge_joint",
                    "bucket_left_tilt_prismatic_joint",
                    "bucket_right_tilt_prismatic_joint",
                ),
            },
        )
        rock_pos_rel_cabin = ObservationTermCfg(
            func=mdp.rock_pos_rel_cabin,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
                "body_cfg": SceneEntityCfg(name="stone"),
            },
        )
        bucket_position_rel_cabin = ObservationTermCfg(
            func=mdp.ee_lin_pos_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        bucket_velocity_rel_cabin = ObservationTermCfg(
            func=mdp.ee_lin_vel_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        cabin_pitch = ObservationTermCfg(
            func=mdp.imu_pitch_from_ypr,
            params={
                "imu_cfg": SceneEntityCfg("imu"),
            },
        )
        last_action = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = True

    policy: RockPolicyCfg = RockPolicyCfg()


@configclass
class TerminationsCfg(ConfigBase):
    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 600},
    )

    too_deep_termination = TerminationTermCfg(
        func=mdp.too_deep_termination,
        time_out=False,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "depth_threshold": -1.0,  # Terminate if bucket goes below this z-coordinate
        },
    )

    stone_x_distance_termination = TerminationTermCfg(
        func=mdp.stone_x_distance_termination,
        time_out=False,
        params={
            "stone_cfg": SceneEntityCfg("stone"),
            "x_distance_threshold": 0.7,  # Terminate if stone moves more than 0.5 units away on x-axis
        },
    )


@configclass
class EventsCfg(ConfigBase):
    randomize_attachment = EventTermCfg(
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
            },
            "dependent_joints": {
                "boom_right_hinge_joint": "boom_left_hinge_joint",
                "bucket_right_tilt_prismatic_joint": "bucket_left_tilt_prismatic_joint",
            },
        },
    )
    reset_stone = EventTermCfg(
        func=mdp.reset_asset_state_uniform,
        mode="reset",
        params={
            # Tell it which asset is the rock:
            "asset_cfg": SceneEntityCfg(name="stone"),
            # Position ranges for x, y, z:
            "position_range": {
                "x": (0.1, 0.1),
                "y": (4, 4),  # no variation in y
                "z": (0.5, 0.5),  # no variation in z
            },
            "limit_range": {
                "x": (0.1, 0.1),
                "y": (2.5, 6.5),  # wide final variation
                "z": (0.5, 0.5),  # wide final variation
            },
            # Orientation ranges for roll, pitch, yaw (in radians):
            "orientation_range": {
                "roll": (0.0, 0.0),  # no roll variation
                "pitch": (0.0, 0.0),  # no pitch variation
                "yaw": (0, 0),  # full yaw variation
            },
            "position_is_center_of_mass": True,
        },
    )


@configclass
class RockRewardsCfg(ConfigBase):
    rock_reach = RewardTermCfg(
        func=mdp.rock_reach_reward,
        # Increase the overall importance of the main task
        weight=15,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "desired_height": 2.0,
        },
    )

    too_deep_penalty = RewardTermCfg(
        func=mdp.too_deep_penalty,
        # Increase penalty
        weight=-10,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "depth_threshold": -0.8,
        },
    )

    chassis_stability_penalty = RewardTermCfg(
        func=mdp.chassis_stability_penalty,
        # Significantly increase penalty for instability
        weight=-20,
        params={
            "imu_cfg": SceneEntityCfg("imu"),
            "min_threshold": 0.087,
        },
    )
    lateral_stone_punishment = RewardTermCfg(
        func=mdp.lateral_stone_punishment,
        # Slightly increase punishment
        weight=-2,
        params={
            "stone_cfg": SceneEntityCfg("stone"),
            "target_y": 4.0,
            "tolerance": 0.75,
            "max_height_threshold": 0.5,
        },
    )
    smooth_movement = RewardTermCfg(
        func=mdp.smooth_control_reward,
        # Increase reward for smooth actions
        weight=0.2,
        params={},
    )

    energy_regularization = RewardTermCfg(
        func=mdp.energy_regularization_penalty,
        # Penalty for high energy usage
        weight=-0.5,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
        },
    )

    bucket_orientation = RewardTermCfg(
        func=mdp.bucket_orientation_reward,
        weight=2.0,
        params={
            "robot_cfg": SceneEntityCfg("robot"),
            "joint_configs": {
                "bucket_rot_motor": 0.0,  # Desired rotation
                "bucket_cyl.cyl_motor": -0.55,  # Desired curl
            },
        },
    )


@configclass
class RockCurriculumCfg(ConfigBase):
    smooth_movement_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "smooth_movement",
            "weight": 2.0,  # Increase reward for smooth actions
            "num_steps": 150_000,
        },
    )

    energy_regularization_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "energy_regularization",
            "weight": -0.1,  # Increase reward for smooth actions
            "num_steps": 150_000,
        },
    )

    energy_regularization_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "energy_regularization",
            "weight": -0.1,  # Increase reward for smooth actions
            "num_steps": 150_000,
        },
    )

    # Excavator position curriculum - starts with excavator in easier joint positions
    excavator_position = CurriculumTermCfg(
        func=mdp.ExcavatorPositionCurriculum,
        params={
            "robot_cfg": SceneEntityCfg(name="robot"),
            "start_steps_per_env": 40_000,
            "end_steps_per_env": 200_000,
        },
    )
    # Rock position curriculum - starts with rocks in easier positions
    rock_position = CurriculumTermCfg(
        func=mdp.RockPositionCurriculum,
        params={
            "start_steps_per_env": 150_000,
            "end_steps_per_env": 300_000,
        },
    )


@configclass
class RockCapturingEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    # override only those we altered
    scene: SceneCfg = SceneCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionCfg = ActionCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RockRewardsCfg = RockRewardsCfg()
    curriculums: RockCurriculumCfg | None = RockCurriculumCfg()
    decimation: int = 1
