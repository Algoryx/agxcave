from agxcave.agxenvs.utils import configclass
from agxcave.agxenvs.managers import ObservationTermCfg, ObservationGroupCfg
from agxcave.agxenvs.managers import RewardTermCfg
from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxtasks.manipulation.push import mdp
from agxcave.agxenvs.assets.generic_robot import GENERIC_ROBOT_CFG
from agxcave.agxenvs.assets.camera import CAMERA_CFG
from agxcave.agxenvs.assets.cart import CART_CFG
from agxcave.agxenvs import ManagerBasedEnv

@configclass
class PushSceneCfg:
    """Configuration for the scene with a robotic arm."""

    # robots
    robot = GENERIC_ROBOT_CFG
    cart = CART_CFG 
    # camera
    camera = CAMERA_CFG

@configclass
class RewardsCfg:
    robot_push_reward_cfg = RewardTermCfg(
        func=mdp.robot_push_reward,
        weight=1.0,
        params={
            "robot_name": "robot",
            "tool_name": "tool",
            "cart_name": "cart",
            "track_name": "cart_track"
        }
    )

@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        """Concatenated observation vector for the SAC policy."""

        joint_angles = ObservationTermCfg(
            func=mdp.joint_angles,
            params={
                "robot_name": "robot",                # adjust if different
                "body_names": ["bottomMiddle", "middleTop"]
            }
        )
        joint_velocities = ObservationTermCfg(
            func=mdp.joint_velocities,
            params={
                "robot_name": "robot",
                "body_names": ["bottomMiddle", "middleTop"]
            }
        )
        tool_pos_xz = ObservationTermCfg(
            func=mdp.tool_pos_xz,
            params={
                "tool_name": "tool"
            }
        )
        tool_minus_cart_xz = ObservationTermCfg(
            func=mdp.tool_minus_cart_xz,
            params={
                "tool_name": "tool",
                "cart_name": "cart"
            }
        )

        # Optional: group settings
        def __post_init__(self):
            self.enable_corruption = False      # no noise
            self.concatenate_terms = True       # concat all outputs

    # Single observation group consumed by the policy network
    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    # a “hard” terminal state (e.g. cart out of bounds)
    cart_oob = TerminationTermCfg(
        func=mdp.cart_out_of_bounds,  # you implement this to return a BoolTensor
        time_out=False,
        params={"cart_name": "cart", "x_limit": 2.5},
    )
    # an externally-defined timeout (e.g. after 500 steps)
    max_steps= TerminationTermCfg(
        func=mdp.time_out,
        time_out=True,
        params={"limit": 500},
    )

class RobotPushingEnvCfg(ManagerBasedEnv):
    """Manager-based RL config for AGX Excavator + Rock task."""

    # --------------- scene / basic blocks -----------------------------------
    scene: PushSceneCfg = PushSceneCfg()
    observations:  ObservationsCfg   = ObservationsCfg()
    rewards:       RewardsCfg        = RewardsCfg()
    terminations:  TerminationsCfg   = TerminationsCfg()

    # --------------- environment settings -----------------------------------
