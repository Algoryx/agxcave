# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers import ObservationGroupCfg, ObservationTermCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    TOOL_TERRAIN_CFG,
    TOOL_PARTICLE_CFG,
    TRACK_TERRAIN_CFG,
)
from agxcave.agxenvs import mdp
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.assets import ArticulationCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import KomatsuExcavatorCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import JointActionCfg
from agxcave.agxtasks.excavator import mdp as excavator_mdp

# Currently, these are the ones which one can parameterize
from agxcave.agxenvs.terrains import TerrainModelCfg


@configclass
class SceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    robot = KomatsuExcavatorCfg(
        plx_model_name="HingeVelocityExcavator",
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "boom": 0.8,
                "arm": -2.0,
                "bucket_curl": -1.0,
            },
            prefer="hinge"
        ),
    )
    terrain = TerrainModelCfg(terrain_material="sand_1")
    bucket_terrain_cm = TOOL_TERRAIN_CFG
    bucket_particle_cm = TOOL_PARTICLE_CFG
    track_terrain_cm = TRACK_TERRAIN_CFG


@configclass
class ActionCfg:
    joint_actions = JointActionCfg(
        asset_name="robot",
        scale={"boom": 0.1, "arm": 0.1, "bucket_curl": 0.1},
        clip={"boom": (-0.5, 0.5), "arm": (-0.5, 0.5)},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_positions = ObservationTermCfg(
            func=mdp.robot_joint_positions,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": ("boom", "arm", "bucket_curl", "bucket_rot", "bucket_tilt"),
                "prefer": "prismatic",
            },
        )
        joint_velocities = ObservationTermCfg(
            func=mdp.robot_joint_velocities,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": ("boom", "arm", "bucket_curl", "bucket_rot", "bucket_tilt"),
                "prefer": "prismatic",
            },
        )
        normalized_joint_forces = ObservationTermCfg(
            func=mdp.joint_effort_norm,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "joint_names": ("boom", "arm", "bucket_curl", "bucket_tilt", "bucket_rot"),
            },
        )
        bucket_position_rel_cabin = ObservationTermCfg(
            func=excavator_mdp.ee_lin_pos_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        bucket_velocity_rel_cabin = ObservationTermCfg(
            func=excavator_mdp.ee_lin_vel_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        cabin_pitch = ObservationTermCfg(
            func=mdp.robot_pitch_from_ypr,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
            },
        )
        last_action = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    # Sparse rewards
    dummy = RewardTermCfg(mdp.dummy_reward, weight=1.0)


@configclass
class TerminationsCfg:

    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=excavator_mdp.time_out,
        time_out=True,
        params={"limit": 10000},
    )


@configclass
class TrenchingBasicFlatEnvCfg(ManagerBasedEnvCfg):

    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: SceneCfg = SceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 1
