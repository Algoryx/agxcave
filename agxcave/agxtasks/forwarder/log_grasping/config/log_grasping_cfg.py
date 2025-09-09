# Viktor Wiberg | viktor.wiberg@algoryx.com

import torch  # TODO remove later
import numpy as np

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.assets.wood_logs.log_pile_cfg import LogPileCfg, WoodLogCfg, LOG_LOG_CM_PARAMS
from agxcave.agxenvs.assets.wood_logs.wood_log import MultiSquareLog
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
)
from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    AssetMaterialRef,
    ContactMaterialCfg,
    LOG_TERRAIN_CFG,
    TOOL_LOG_CFG,
)
from agxcave.agxenvs import mdp
from agxcave.agxtasks.forwarder.forwarder_base_cfg import ForwarderBaseEnvCfg, ForwarderSceneCfg


@configclass
class LogGraspingSceneCfg(ForwarderSceneCfg):
    log_pile = LogPileCfg(
        num_logs=11,
        position=(-1, -6, 0),
        sigma_pos=0.1,
        sigma_rot=np.deg2rad(0),
        wood_log_cfg=WoodLogCfg(class_type=MultiSquareLog, diameter=0.4, length=5.5),
    )
    log_log_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="log_pile"),
        entity2=AssetMaterialRef(asset_name="log_pile"),
        mode="create",
        parameters=LOG_LOG_CM_PARAMS,
    )

    log_terrain_cm = LOG_TERRAIN_CFG
    grapple_log_cm = TOOL_LOG_CFG


# TODO
@configclass
class GrapsingRewardsCfg:
    dummy = RewardTermCfg(
        func=lambda _: torch.tensor(1),
        weight=1.0,
    )


# TODO
@configclass
class GraspingObservationsCfg:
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
class LogGraspingEnvCfg(ForwarderBaseEnvCfg):
    # Update the ones we changes
    scene: LogGraspingSceneCfg = LogGraspingSceneCfg()
    rewards: GrapsingRewardsCfg = GrapsingRewardsCfg()
    observations: GraspingObservationsCfg = GraspingObservationsCfg()

    def __post_init__(self):
        '''
        Remove driving and turning action
        '''
        self.actions.drive = None
        self.actions.steer = None
