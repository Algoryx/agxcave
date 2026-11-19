# Viktor Wiberg | viktor.wiberg@algoryx.com

import math

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.sensors import IdealIMUCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import (
    FORWARDER_TIRE_TERRAIN_CFG,
    KOMATSU_FORWARDER_CFG,
)
from agxcave.agxenvs.terrains import (
    DeformableTerrainCfg,
    HeightfieldGeneratorCfg,
    RigidTerrainCfg,
    TerrainBaseCfg,
)
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import ExplicitFunctionCfg
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.mdp.actions.actions_cfg import VehicleActionCfg
from agxcave.agxenvs import mdp


@configclass
class _BaseNavigationSceneCfg(InteractiveSceneCfg):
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
        attachment_frame_name=robot.plx_cfg.get_full_name("FrontFrame.front_frame_observer"),
        euler_angle_adjustment=(0.0, 0.0, -math.pi / 2),
    )
    terrain: TerrainBaseCfg = MISSING
    tire_terrain_cm = FORWARDER_TIRE_TERRAIN_CFG


@configclass
class NavigationSceneCfg(_BaseNavigationSceneCfg):
    terrain = DeformableTerrainCfg(
        terrain_material="dirt_1",
        element_size=0.2,
        render_heights=False,
        render_compaction=True,
    )


@configclass
class RigidTerrainNavigationSceneCfg(_BaseNavigationSceneCfg):
    terrain = RigidTerrainCfg(
        name="RigidForwarderTerrain",
        material_name="RigidForwarderTerrainMaterial",
        color=(0.45, 0.55, 0.38),
        num_elements_x=301,
        num_elements_y=301,
        element_size=0.25,
        heightfield=HeightfieldGeneratorCfg(
            recipe=ExplicitFunctionCfg(
                function=(
                    "0.60*np.sin(2*np.pi*np.sqrt(x**2 + y**2)/10.0)*np.clip((np.sqrt(x**2 + y**2)-7.0)/5.0, 0, 1)"
                )
            )
        ),
    )


@configclass
class NavigationActionCfg(ConfigBase):
    vehicle_actions = VehicleActionCfg(
        asset_name="robot",
        command_names=("speed", "steering"),
    )


# TODO Add reward function (like its a small thing to do)
@configclass
class NavigationRewardsCfg(ConfigBase):
    dummy = RewardTermCfg(
        func=mdp.dummy_reward,
        weight=1.0,
    )


# TODO Add observation space
@configclass
class NavigationObservationsCfg(ConfigBase):
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_dummy = ObservationTermCfg(
            func=mdp.dummy_observation,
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
class NavigationEnvCfg(ManagerBasedEnvCfg):
    # Only override those we changed.
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: NavigationSceneCfg = NavigationSceneCfg()
    actions: NavigationActionCfg = NavigationActionCfg()
    rewards: NavigationRewardsCfg = NavigationRewardsCfg()
    observations: NavigationObservationsCfg = NavigationObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10


@configclass
class RigidTerrainNavigationEnvCfg(NavigationEnvCfg):
    scene: RigidTerrainNavigationSceneCfg = RigidTerrainNavigationSceneCfg()
