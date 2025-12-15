# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.excavator.trenching.config.trenching_cfg import TrenchingEnvCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import JointActionCfg


@configclass
class ActionCfg:
    joint_actions = JointActionCfg(
        asset_name="robot",
        joint_names=("boom", "arm", "bucket_curl"),
        scale={"boom": 0.1, "arm": 0.1, "bucket_curl": 0.1},
        clip={"boom": (-0.5, 0.5), "arm": (-0.5, 0.5)},
    )


@configclass
class TrenchingEasyEnvCfg(TrenchingEnvCfg):
    '''
    Class that removes changes attributes from parent to make the task easier.
    '''

    actions: ActionCfg = ActionCfg()
