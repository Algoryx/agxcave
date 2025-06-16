# Viktor Wiberg | viktor.wiberg@algoryx.com

import torch  # TODO remove later

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.common import VIEWER_CFG
from agxcave.agxenvs.assets.komatsu_excavator_cfg import KOMATSU_EXCAVATOR_CFG
from agxcave.agxenvs.terrains import TerrainGeneratorCfg, FlatTerrainCfg
from agxcave.agxtasks.manipulation.excavate.mdp import JointVelocityActionCfg
import agxcave.agxenvs.mdp.terminations as terminations

# from agxcave.agxenvs.managers.scene_entity_cfg import SceneEntityCfg


@configclass
class ExcavateSceneCfg(InteractiveSceneCfg):
    viewer = VIEWER_CFG
    robot = KOMATSU_EXCAVATOR_CFG
    terrain = TerrainGeneratorCfg(
        terrain_type="generator",
        terrain_generator=FlatTerrainCfg(
            terrain_size_x=30,
            terrain_size_y=30,
            element_size=0.2,
            terrain_material="DIRT_1",
            height=0.0,
        ),
    )


@configclass
class ActionCfg:
    # a single 1-D term that controls hinge "bottomMiddle"
    joint_velocity = JointVelocityActionCfg(
        asset_name="robot",
        signal_names=[
            "in_vel_l_boom_cyl",
            "in_vel_r_boom_cyl",
            "in_vel_arm_cyl",
            "in_vel_bucket_cyl",
            "in_vel_bucket_rot",
            "in_vel_l_tilt_cyl",
            "in_vel_r_tilt_cyl",
        ],  # MUST match signal interface in excavator.openplx
    )


@configclass
class RewardsCfg:
    dummy = RewardTermCfg(
        func=lambda _: torch.tensor(1),
        weight=1.0,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        """Concatenated observation vector for the SAC policy."""

        joint_dummy = ObservationTermCfg(
            func=lambda: torch.tensor(1),
        )


@configclass
class TerminationsCfg:
    # an externally-defined timeout (e.g. after 500 steps)
    max_steps = TerminationTermCfg(
        func=terminations.time_out,
        time_out=True,
        params={"limit": 100},
    )


@configclass
class ExcavationEnvCfg(ManagerBasedEnvCfg):
    # required
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: ExcavateSceneCfg = ExcavateSceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10

    # Optional
    # commands: CommandsCfg = CommandsCfg()
    # teleoperation: KeyboardCfg = KeyboardCfg()
    # events: EventsCfg = EventsCfg()
