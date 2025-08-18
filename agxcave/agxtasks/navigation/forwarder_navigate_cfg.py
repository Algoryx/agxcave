# Viktor Wiberg | viktor.wiberg@algoryx.com

import torch  # TODO remove later

import agxSDK

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
import agxcave.agxenvs.assets.KomatsuForwarder.control_signals as ctrl_sgns
from agxcave.agxenvs.terrains import TerrainModelCfg, GaussianFnCfg
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
    TerminationTermCfg,
    JointActionTerm,
    JointActionCfg,
)
from agxcave.agxenvs.scene.materials.contact_material_cfg import TIRE_TERRAIN_CFG
from agxcave.agxenvs.ui import KeyboardControlCfg
from agxcave.agxenvs import mdp


@configclass
class ForwarderNavigateSceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(1, -30, 15),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    scene_decorator = SceneDecoratorCfg(actions_to_screen=True, observations_to_screen=True)
    robot = KOMATSU_FORWARDER_CFG
    terrain = TerrainModelCfg(
        terrain_material="sand_1",
        height_fn_cfg=GaussianFnCfg(
            amplitude=1.5,
            center=(9.0, 0.0),
            sigma_x=2.0,
            sigma_y=4.0,
        ),
        render_heights=False,
        render_compaction=True,
    )
    tire_terrain_cm = TIRE_TERRAIN_CFG


@configclass
class ActionCfg:
    drive = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.drive_velocity_input,
        scale=1,
        clip=None,
    )
    steer = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.articulation_velocity_input,
        scale=1,
        clip=None,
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
        joint_dummy = ObservationTermCfg(
            func=lambda _: torch.tensor([1.0]).unsqueeze(0),
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    # an externally-defined timeout (e.g. after 100 steps)
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 1000},
    )


@configclass
class KeyboardCfg:
    keyboard_control = KeyboardControlCfg(
        joint_mappings={
            "Drive": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_Up,
                key_negative=agxSDK.GuiEventListener.KEY_Down,
                doc="'Up'/'Down' for positive/negative",
                increment=0.5,
                max_value=1.0,
                min_value=-1.0,
            ),
            "Steer": KeyboardControlCfg.JointKeyMappingCfg(
                key_positive=agxSDK.GuiEventListener.KEY_Left,
                key_negative=agxSDK.GuiEventListener.KEY_Right,
                doc="'Left'/'Right' for positive/negative",
                increment=0.1,
                max_value=0.5,
                min_value=-0.5,
            ),
        }
    )


@configclass
class NavigateEnvCfg(ManagerBasedEnvCfg):
    # required
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: ForwarderNavigateSceneCfg = ForwarderNavigateSceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10

    # Optional
    teleoperation: KeyboardCfg = KeyboardCfg()
    #  events: EventsCfg = EventsCfg()
    # commands: CommandsCfg = CommandsCfg()
