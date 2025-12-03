# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

# PPO-optimized config for easier rock capturing learning

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_cfg import RockCapturingEnvCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import JointActionCfg


@configclass
class ActionWithoutRotCfg:
    joint_actions = JointActionCfg(
        asset_name="robot",
        joint_names=("boom", "arm", "bucket_curl", "bucket_tilt"),
        scale={"boom": 0.1, "arm": 0.1, "bucket_curl": 0.1, "bucket_tilt": 0.1},
        clip={"boom": (-0.5, 0.5), "arm": (-0.5, 0.5)},
    )


@configclass
class ActionWithoutTiltCfg:
    joint_actions = JointActionCfg(
        asset_name="robot",
        joint_names=("boom", "arm", "bucket_curl", "bucket_rot"),
        scale={"boom": 0.1, "arm": 0.1, "bucket_curl": 0.1, "bucket_rot": 0.35},
        clip={"boom": (-0.5, 0.5), "arm": (-0.5, 0.5), "bucket_rot": (-0.9, 0.9)},
    )


@configclass
class RockCapturingEasyEnvCfg(RockCapturingEnvCfg):

    actions: ActionWithoutRotCfg = ActionWithoutRotCfg()

    def __post_init__(self):
        super().__post_init__()

        self.terminations.max_steps.params["limit"] = 500
        # Disable bucket rotation and tilt to simplify action space
        #self.actions.bucket_tilt = None
        self.curriculums = None
        self.scene.stone.density = 2000.0
        self.scene.stone.scale = (0.0006, 0.0006, 0.0006)
        #self.events.reset_stone.params["position_range"]["y"] = (4, 4)

@configclass
class RockCapturingEasy2EnvCfg(RockCapturingEnvCfg):

    actions: ActionWithoutTiltCfg = ActionWithoutTiltCfg()

    def __post_init__(self):
        super().__post_init__()

        self.terminations.max_steps.params["limit"] = 500
        # Disable bucket rotation and tilt to simplify action space
        self.scene.stone.density = 2000.0
        self.scene.stone.scale = (0.0006, 0.0006, 0.0006)
