# Viktor Wiberg | viktor.wiberg@algoryx.com
# Karam Daaboul | daaboul@fzi.de

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.mdp.actions.joint_actions
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import EventTermCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.managers import JointActionTerm, JointActionCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    TOOL_TERRAIN_CFG,
    TOOL_PARTICLE_CFG,
    TRACK_TERRAIN_CFG,
)
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator_cfg import (
    KOMATSU_EXCAVATOR_CFG,
)
import agxcave.agxenvs.assets.KomatsuExcavator.control_signals as ctrl_sgns
from agxcave.agxenvs.terrains import TerrainModelCfg
from agxcave.agxtasks.excavator import mdp


@configclass
class ExcavatorSceneCfg(InteractiveSceneCfg):

    viewer = ViewerCfg(
        eye=(16, 3, 5),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    robot = KOMATSU_EXCAVATOR_CFG
    terrain = TerrainModelCfg(
        terrain_material="sand_1",
        render_heights=False,
        render_compaction=True,
    )

    bucket_terrain_cm = TOOL_TERRAIN_CFG
    bucket_particle_cm = TOOL_PARTICLE_CFG
    track_terrain_cm = TRACK_TERRAIN_CFG



@configclass
class ActionCfg:
    joint_velocity = mdp.JointVelocityActionCfg(asset_name="robot", joint_names=[".*"],
                                                scale=0.5)

    boom = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=excavator_control.,
        scale=0.1,
        clip=(-0.5, 0.5),
    )
    arm = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.arm_velocity_input,
        scale=0.1,
        clip=(-0.5, 0.5),
    )
    bucket_curl = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_curl_velocity_input,
        scale=0.1,
        clip=None,
    )

    bucket_rot: JointActionCfg | None = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_rot_velocty_input,
        scale=0.35,
        clip=(-0.9, 0.9),
    )
    bucket_tilt: JointActionCfg | None = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.bucket_tilt_velocity_input,
        scale=0.1,
    )


@configclass
class RewardsCfg:
    dummy_reward = RewardTermCfg(
        func=mdp.dummy_reward,
        weight=1.0,
        params={}
    )

@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_positions = ObservationTermCfg(
            func=mdp.signal_values,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "signal_names": [
                    "pos_l_boom_cyl",  # pos_r_boom_cyl gives the same value
                    "pos_arm_cyl",
                    "pos_bucket_cyl",
                    "pos_bucket_hinge",
                    "pos_bucket_l_tilt_cyl",
                ],
            },
        )
        joint_velocities = ObservationTermCfg(
            func=mdp.signal_values,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "signal_names": [
                    "vel_l_boom_cyl",
                    "vel_arm_cyl",
                    "vel_bucket_cyl",
                    "vel_bucket_hinge",
                    "vel_bucket_l_tilt_cyl",
                ],
            },
        )
        normalized_joint_forces = ObservationTermCfg(
            func=mdp.joint_effort_norm,
            params={
                "joint_motor_names": [
                    f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.left_boom_cyl.cyl_motor",
                    f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.arm_cyl.cyl_motor",
                    f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.bucket_cyl.cyl_motor",
                    f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.bucket_rot_motor",
                    f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.left_tilt_cyl.cyl_motor",
                ],
            },
        )
        bucket_position_rel_cabin = ObservationTermCfg(
            func=mdp.ee_lin_pos_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        bucket_velocity_rel_cabin = ObservationTermCfg(
            func=mdp.ee_lin_vel_c, params={"robot_cfg": SceneEntityCfg(name="robot")}
        )
        cabin_pitch = ObservationTermCfg(
            func=mdp.robot_pitch_from_ypr,
            params={
                "robot_cfg": SceneEntityCfg(name="robot"),
            },
        )
        last_action = ObservationTermCfg(
            func=mdp.last_action
        )

        def __post_init__(self):
            # Keep images separate, not concatenated
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

@configclass
class TerminationsCfg:
    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 600},
    )

@configclass
class EventsCfg:
    randomize_attachment = EventTermCfg(
        func=mdp.reset_joints_from_range,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name="robot"),
            "position_range": {
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightBoomPrismatic": (0.05, 0.05),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.ArmPrismatic": (-0.65, 0.15),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.BucketPrismatic": (-0.6, -0.45),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightTiltPrismatic": (0, 0),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.TiltRotHinge": (0, 0),
            },
            "limit_range": {
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightBoomPrismatic": (0.05, 0.125),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.ArmPrismatic": (0.3, 0.5),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.BucketPrismatic": (-0.2, -0.2),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.RightTiltPrismatic": (0, 0),
                f"{KOMATSU_EXCAVATOR_CFG.plx_model_name}.TiltRotHinge": (0, 0),
            },
        },
    )

@configclass
class ExcavatorBaseEnvCfg(ManagerBasedEnvCfg):
    # required
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: ExcavatorSceneCfg = ExcavatorSceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 1
    events: EventsCfg = EventsCfg()
