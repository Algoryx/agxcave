# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg, ResetRelaxationCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.terrains import TerrainModelCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import TIRE_TERRAIN_CFG
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.mdp.actions.actions_cfg import VehicleActionCfg
from agxcave.agxenvs import mdp


@configclass
class NavigationSceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(1, -30, 15),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    scene_decorator = SceneDecoratorCfg(actions_to_screen=True, observations_to_screen=True)
    robot = KOMATSU_FORWARDER_CFG
    reset_relaxation = ResetRelaxationCfg(max_steps=5, fail_on_unstable=False)
    terrain = TerrainModelCfg(
        terrain_material="dirt_1",
        element_size=0.2,
        render_heights=False,
        render_compaction=True,
    )
    tire_terrain_cm = TIRE_TERRAIN_CFG


@configclass
class NavigationActionCfg:
    vehicle_actions = VehicleActionCfg(
        asset_name="robot",
        command_names=("speed", "steering"),
    )


# TODO Add reward function (like its a small thing to do)
@configclass
class NavigationRewardsCfg:
    dummy = RewardTermCfg(
        func=mdp.dummy_reward,
        weight=1.0,
    )


# TODO Add observation space
@configclass
class NavigationObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_dummy = ObservationTermCfg(
            func=mdp.dummy_observation,
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 600},
    )


@configclass
class NavigationEnvCfg(ManagerBasedEnvCfg):
    # Only override those we changed.
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: NavigationSceneCfg = NavigationSceneCfg()
    actions: NavigationActionCfg = NavigationActionCfg()
    rewards: NavigationRewardsCfg = NavigationRewardsCfg()
    observations: NavigationObservationsCfg = NavigationObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10
