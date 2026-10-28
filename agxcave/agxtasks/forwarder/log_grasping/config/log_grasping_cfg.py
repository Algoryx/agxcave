# Viktor Wiberg | viktor.wiberg@algoryx.com
import numpy as np

import math

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import (
    FORWARDER_GRAPPLE_LOG_CFG,
    FORWARDER_TIRE_TERRAIN_CFG,
    KOMATSU_FORWARDER_CFG,
)
from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import LogPileCfg, WoodLogCfg, LOG_LOG_CM_PARAMS
from agxcave.agxenvs.assets.wood_logs.wood_log import MultiSquareLog
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.mdp.actions.actions_cfg import JointVelocityActionCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    FrictionModelCfg,
)
from agxcave.agxenvs.terrains import DeformableTerrainCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.sensors import IdealIMUCfg
from agxcave.agxenvs import mdp
from .contact_material_cfg import LOG_TERRAIN_CFG


@configclass
class LogGraspingSceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(1, -30, 15),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    scene_decorator = SceneDecoratorCfg(
        enable_shaders=False,
        actions_to_screen=True,
        observations_to_screen=True,
    )
    robot = KOMATSU_FORWARDER_CFG
    imu = IdealIMUCfg(
        attachment_frame_name="front_frame_observer",
        euler_angle_adjustment=(0.0, 0.0, -math.pi / 2),
    )
    terrain = DeformableTerrainCfg(
        terrain_material="dirt_1",
        element_size=0.2,
        render_heights=False,
        render_compaction=True,
    )
    tire_terrain_cm = FORWARDER_TIRE_TERRAIN_CFG
    log_pile = LogPileCfg(
        num_logs=11,
        position=(-1, -6, 0),
        sigma_pos=0.1,
        sigma_rot=np.deg2rad(0),
        wood_log_cfg=WoodLogCfg(class_type=MultiSquareLog, diameter=0.4, length=5.5),
    )
    log_log_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="log_pile", material_name="LogMaterial"),
        entity2=AssetMaterialRef(asset_name="log_pile", material_name="LogMaterial"),
        mode="create",
        parameters=LOG_LOG_CM_PARAMS,
        friction_model=FrictionModelCfg(),
    )

    log_terrain_cm = LOG_TERRAIN_CFG
    grapple_log_cm = FORWARDER_GRAPPLE_LOG_CFG


@configclass
class ActionCfg(ConfigBase):
    joint_actions = JointVelocityActionCfg(
        asset_name="robot",
        scale={
            "slew_hinge_joint": 0.5,
            "boom_prismatic_joint": 0.2,
            "stick_prismatic_joint": 0.2,
            "extension_prismatic_joint": 0.8,
            "grapple_grip_hinge_joint": 0.8,
            "grapple_rotate_hinge_joint": 0.5,
        },
    )


# TODO
@configclass
class GrapsingRewardsCfg(ConfigBase):
    dummy = RewardTermCfg(
        func=mdp.dummy_reward,
        weight=1.0,
    )


# TODO
@configclass
class GraspingObservationsCfg(ConfigBase):
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_angles = ObservationTermCfg(
            func=mdp.signal_values,
            params={
                "asset_cfg": SceneEntityCfg(name="robot"),
                "signal_names": [
                    "slew_angle",
                    "boom_cylinder_pos",
                    "stick_cylinder_pos",
                    "extension_pos",
                    "grapple_angle",
                    "grapple_rot_angle",
                ],
            },
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg(ConfigBase):
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 600},
    )


@configclass
class LogGraspingEnvCfg(ManagerBasedEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: LogGraspingSceneCfg = LogGraspingSceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: GrapsingRewardsCfg = GrapsingRewardsCfg()
    observations: GraspingObservationsCfg = GraspingObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10
