# Viktor Wiberg | viktor.wiberg@algoryx.com

from typing import Optional
import torch  # TODO remove later

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg
from agxcave.agxenvs.scene.scene_decorator_cfg import SceneDecoratorCfg
from agxcave.agxenvs.common import ViewerCfg
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
import agxcave.agxenvs.assets.KomatsuForwarder.control_signals as ctrl_sgns
from agxcave.agxenvs.terrains import TerrainModelCfg
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
    TerminationTermCfg,
    JointActionTerm,
    JointActionCfg,
)
from agxcave.agxenvs.scene.materials.contact_material_cfg import TIRE_TERRAIN_CFG
from agxcave.agxenvs import mdp


@configclass
class ForwarderSceneCfg(InteractiveSceneCfg):
    viewer = ViewerCfg(
        eye=(1, -30, 15),
        center=(1, 3, 2),
        up=(0, 0, 1),
    )
    scene_decorator = SceneDecoratorCfg(actions_to_screen=True, observations_to_screen=True)
    robot = KOMATSU_FORWARDER_CFG
    terrain = TerrainModelCfg(
        terrain_material="dirt_1",
        element_size=0.2,
        render_heights=False,
        render_compaction=True,
    )
    tire_terrain_cm = TIRE_TERRAIN_CFG


@configclass
class ActionCfg:
    drive: Optional[JointActionCfg] = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.drive_velocity_input,
        scale=1,
        clip=None,
    )
    steer: Optional[JointActionCfg] = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.articulation_velocity_input,
        scale=1,
        clip=None,
    )
    slew: Optional[JointActionCfg] = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.slew_velocity_input,
        scale=0.5,
    )
    boom: Optional[JointActionCfg] = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.boom_velocity_input,
        scale=0.2,
    )
    stick: Optional[JointActionCfg] = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.stick_velocity_input,
        scale=0.2,
    )
    extension: Optional[JointActionCfg] = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.extension_velocity_input,
        scale=0.8,
    )
    grapple_grip: Optional[JointActionCfg] = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.grapple_grip_velocity_input,
        scale=0.8,
    )
    grapple_rotate: Optional[JointActionCfg] = JointActionCfg(
        asset_name="robot",
        class_type=JointActionTerm,
        control_signal=ctrl_sgns.grapple_rotate_velocity_input,
        scale=0.5,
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
    max_steps = TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 600},
    )


@configclass
class ForwarderBaseEnvCfg(ManagerBasedEnvCfg):
    # required
    sim: SimulationCfg = SimulationCfg(dt=1 / 60, headless=False)
    scene: ForwarderSceneCfg = ForwarderSceneCfg()
    actions: ActionCfg = ActionCfg()
    rewards: RewardsCfg = RewardsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    decimation: int = 10
