from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxtasks.excavator.bucket_filling.config.bucket_filling_cfg import BucketFillingEnvCfg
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
class BucketFillingEasyEnvCfg(BucketFillingEnvCfg):
    """
    Class that removes changes attributes from parent to make the task easier.
    """

    actions: ActionCfg = ActionCfg()
