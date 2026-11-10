# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxtasks.excavator.scene_cfg import ExcavatorSceneCfg
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.terrains import DeformableTerrainCfg, HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import FlatCfg, AndMountainsInHorizonCfg
from agxcave.agxenvs.scene import ResetRelaxationCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs import mdp
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.sensors import IdealIMUCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    BUCKET_PARTICLE_CFG,
    BUCKET_TERRAIN_CFG,
    KOMATSU_EXCAVATOR_CFG,
    TRACK_TERRAIN_CFG,
)
from agxcave.agxtasks.excavator.mdp.actions.excavator_action_cfg import (
    ExcavatorJointVelocityActionCfg,
)
from agxcave.agxtasks.excavator import mdp as excavator_mdp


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
    terrain = DeformableTerrainCfg(
        heightfield=HeightfieldGeneratorCfg(recipe=FlatCfg() + AndMountainsInHorizonCfg(width=28, height_scale=0.4)),
        terrain_material="sand_1",
        visual_texture_scale=(8.0, 8.0),
    )
    bucket_terrain_cm = BUCKET_TERRAIN_CFG
    bucket_particle_cm = BUCKET_PARTICLE_CFG
    track_terrain_cm = TRACK_TERRAIN_CFG


@configclass
class ActionCfg(ConfigBase):
    joint_actions = ExcavatorJointVelocityActionCfg(
        joint_names=(
            "boom_left_hinge_joint",
            "arm_hinge_joint",
            "bucket_curl_hinge_joint",
            "bucket_rot_hinge_joint",
            "bucket_left_tilt_prismatic_joint",
        ),
        asset_name="robot",
        scale={
            "boom_left_hinge_joint": 0.5,
            "arm_hinge_joint": 0.5,
            "bucket_curl_hinge_joint": 1.0,
        },
        clip={
            "boom_left_hinge_joint": (-0.5, 0.5),
        },
    )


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
                    "boom_left_prismatic_joint",
                    "boom_right_prismatic_joint",
                    "arm_prismatic_joint",
                    "bucket_curl_prismatic_joint",
                    "bucket_rot_hinge_joint",
                    "bucket_left_tilt_prismatic_joint",
                    "bucket_right_tilt_prismatic_joint",
                ),
            },
        )
        bucket_position_rel_cabin = ObservationTermCfg(
            func=excavator_mdp.ee_lin_pos_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        bucket_velocity_rel_cabin = ObservationTermCfg(
            func=excavator_mdp.ee_lin_vel_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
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

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg(ConfigBase):
    # Sparse rewards
    dummy = RewardTermCfg(mdp.dummy_reward, weight=1.0)


@configclass
class TerminationsCfg(ConfigBase):
    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=excavator_mdp.time_out,
        time_out=True,
        params={"limit": 10000},
    )


@configclass
class TrenchingBasicFlatEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 100, headless=False)
    scene: SceneCfg = SceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10
