import math
import torch
import agxcave.envs.mdp as mdp
from agxcave.envs.utils import configclass

from agxcave.envs.managers import ObservationTermCfg
from agxcave.envs.managers import RewardTermCfg
from agxcave.envs.assets import KomatsuExcavator
from agxcave.envs import ManagerBasedEnv
from agxcave.envs.scene import SceneEntityCfg

from env.terrain import Terrain
from agxPythonModules.utils.environment import application, simulation, root, init_app
from agxPythonModules.models.excavators.excavator365 import Excavator365


@configclass
class ExcavatorSceneCfg(SceneEntityCfg):
    """Configuration for the scene with a robotic arm."""

    # terrain
    terrain = Terrain(simulation(), root())
    # robots
    robot= Excavator365()

    # Fix near and far plane of camera to remove some flickering
    camera_data = application().getCameraData()
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 5000
    application().applyCameraData(camera_data)


@configclass
class ObservationsCfg:

    @configclass
    class PolicyCfg(ObservationGroupCfg):
        """Concatenated observation vector for the SAC policy."""

        # -- individual terms (order is preserved) --
        excavator      = ObservationTermCfg(func=mdp.excavator_observation, 
                                            params={"asset_cfg": "excavator"})
        rock_position  = ObservationTermCfg(func=mdp.rock_position_in_under_carriage_body, 
                                            params={"asset_cfg": "excavator", "object_name": "rock"})
        bucket_position= ObservationTermCfg(func=mdp.bucket_position_in_under_carriage_body,
                                            params={"asset_cfg": "excavator"})
        chassis_tilt   = ObservationTermCfg(func=mdp.euler_ang_in_under_carriage_body,
                                            params={"asset_cfg": "excavator"})
        target_position= ObservationTermCfg(func=mdp.target_position_in_under_carriage_body,
                                            params={"asset_cfg": "excavator", "target_attr": "target_position"})

        # group-level settings
        def __post_init__(self):
            self.enable_corruption = False      # no noise / modifiers for now
            self.concatenate_terms = True       # ⇒ manager cat()s along last dim

    # single observation group consumed by the policy network
    policy: PolicyCfg = PolicyCfg()

# ───────────────────────────── REWARDS ────────────────────────────────────── #
@configclass
class RewardsCfg:
    """Weighted reward terms (positive = reward, negative = penalty)."""
    tilt_penalty = RewardTermCfg(func=mdp.chassis_tilt, weight=-1.0,
                                 params={"robot_name": "excavator"}
                                 )
    rock_error_x = RewardTermCfg(func=mdp.rock_target_error_x,weight=1/13.0,
                                 params={"robot_name": "excavator", "object_name": "rock"}
                                 )
    rock_error_z = RewardTermCfg(func=mdp.rock_target_error_z, weight=0.5/4.0, 
                                 params={"robot_name": "excavator", "object_name": "rock"}
                                 )
    ctrl_energy = RewardTermCfg(func=mdp.control_energy, weight=-0.01,
                                params={"robot_name": "excavator"}
                                )
    rock_oob_pun = RewardTermCfg(func=mdp.rock_oob,weight=-1.0,
                                 params={"robot_name": "excavator", "object_name": "rock"}
                                 )
    smooth = RewardTermCfg(func=mdp.action_rate_l2,weight=-0.1)
    is_alive = RewardTermCfg(func=mdp.is_alive, weight=0.0)
    task_terminated = RewardTermCfg(func=mdp.is_terminated,weight=0.0)

# ─────────────────────────────── ENVIRONMENT ───────────────────────────────── #
class ExcavatorRockCapturingEnvCfg(ManagerBasedAGXEnv):
    """Manager-based RL config for AGX Excavator + Rock task."""

    # --------------- scene / basic blocks -----------------------------------
    scene: ExcavatorSceneCfg = ExcavatorSceneCfg()
    observations:  ObservationsCfg   = ObservationsCfg()
    rewards:       RewardsCfg        = RewardsCfg()

    # --------------- sim-level & viewer tweaks ------------------------------
    #sim: SimCfg = SimCfg()          # inherit default physics settings
