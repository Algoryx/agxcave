# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxtasks.excavator.trenching.config.trenching_cfg import TrenchingEnvCfg
from agxcave.agxtasks.excavator.mdp.actions.excavator_action_cfg import (
    ExcavatorJointVelocityActionCfg,
)


@configclass
class ActionCfg(ConfigBase):
    joint_actions = ExcavatorJointVelocityActionCfg(
        asset_name="robot",
        joint_names=(
            "boom_left_hinge_joint",
            "arm_hinge_joint",
            "bucket_curl_hinge_joint",
        ),
        scale={
            "boom_left_hinge_joint": 0.2,
            "arm_hinge_joint": 0.2,
            "bucket_curl_hinge_joint": 0.4,
        },
        clip={
            "boom_left_hinge_joint": (-0.5, 0.5),
            "arm_hinge_joint": (-0.5, 0.5),
        },
    )


@configclass
class TrenchingEasyEnvCfg(TrenchingEnvCfg):
    """
    Class that removes changes attributes from parent to make the task easier.
    """

    actions: ActionCfg = ActionCfg()
