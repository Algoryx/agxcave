# Karam Daaboul | daaboul@fzi.de
# Viktor Wiberg | viktor.wiberg@algoryx.com

# PPO-optimized config for easier rock capturing learning

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxtasks.excavator.rock_capturing.config.rock_capturing_cfg import RockCapturingEnvCfg
from agxcave.agxtasks.excavator.mdp.actions.excavator_action_cfg import (
    ExcavatorJointVelocityActionCfg,
)


@configclass
class ActionWithoutRotCfg(ConfigBase):
    joint_actions = ExcavatorJointVelocityActionCfg(
        asset_name="robot",
        joint_names=(
            "boom_left_hinge_joint",
            "arm_hinge_joint",
            "bucket_curl_hinge_joint",
            "bucket_left_tilt_prismatic_joint",
        ),
        scale={
            "boom_left_hinge_joint": 0.1,
            "arm_hinge_joint": 0.1,
            "bucket_curl_hinge_joint": 0.1,
            "bucket_left_tilt_prismatic_joint": 0.1,
        },
        clip={
            "boom_left_hinge_joint": (-0.5, 0.5),
            "arm_hinge_joint": (-0.5, 0.5),
        },
    )


@configclass
class ActionWithoutTiltCfg(ConfigBase):
    joint_actions = ExcavatorJointVelocityActionCfg(
        asset_name="robot",
        joint_names=(
            "boom_left_hinge_joint",
            "arm_hinge_joint",
            "bucket_curl_hinge_joint",
            "bucket_rot_hinge_joint",
        ),
        scale={
            "boom_left_hinge_joint": 0.1,
            "arm_hinge_joint": 0.1,
            "bucket_curl_hinge_joint": 0.1,
            "bucket_rot_hinge_joint": 0.35,
        },
        clip={
            "boom_left_hinge_joint": (-0.5, 0.5),
            "arm_hinge_joint": (-0.5, 0.5),
            "bucket_rot_hinge_joint": (-0.9, 0.9),
        },
    )


@configclass
class RockCapturingEasyEnvCfg(RockCapturingEnvCfg):
    actions: ActionWithoutRotCfg = ActionWithoutRotCfg()

    def __post_init__(self):
        super().__post_init__()

        self.terminations.max_steps.params["limit"] = 500
        # Disable bucket rotation and tilt to simplify action space
        # self.actions.bucket_tilt = None
        self.curriculums = None
        self.scene.stone.density = 2000.0
        self.scene.stone.scale = (0.0006, 0.0006, 0.0006)
        # self.events.reset_stone.params["position_range"]["y"] = (4, 4)


@configclass
class RockCapturingEasy2EnvCfg(RockCapturingEnvCfg):
    actions: ActionWithoutTiltCfg = ActionWithoutTiltCfg()

    def __post_init__(self):
        super().__post_init__()

        self.terminations.max_steps.params["limit"] = 500
        # Disable bucket rotation and tilt to simplify action space
        self.scene.stone.density = 2000.0
        self.scene.stone.scale = (0.0006, 0.0006, 0.0006)
