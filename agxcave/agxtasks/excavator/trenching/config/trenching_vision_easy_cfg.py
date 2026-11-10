# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.terrains import HeightfieldGeneratorCfg
from agxcave.agxtasks.excavator.trenching.config.trenching_vision_cfg import TrenchingVisionEnvCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import FlatCfg, AndMountainsInHorizonCfg
from agxcave.agxtasks.excavator.mdp.actions.excavator_action_cfg import (
    ExcavatorJointVelocityActionCfg,
)


@configclass
class Action2DCfg(ConfigBase):
    joint_actions = ExcavatorJointVelocityActionCfg(
        asset_name="robot",
        joint_names=(
            "boom_left_hinge_joint",
            "arm_hinge_joint",
            "bucket_curl_hinge_joint",
        ),
        scale={
            "boom_left_hinge_joint": 0.3,
            "arm_hinge_joint": 0.3,
            "bucket_curl_hinge_joint": 0.8,
        },
        clip={
            "boom_left_hinge_joint": (-0.5, 0.5),
            "arm_hinge_joint": (-0.5, 0.5),
        },
    )


@configclass
class TrenchingVisionEasyEnvCfg(TrenchingVisionEnvCfg):
    """
    Class that removes/overrides attributes from parent to make the task easier.
    """

    # override action cfg
    actions: Action2DCfg = Action2DCfg()

    def __post_init__(self):
        self.terminations.base_motion = None
        self.terminations.bucket_height_above_soil = None

        # No domain randomization
        self.events.randomize_terrain_bulk_props = None
        self.events.randomize_tool_terrain_cm_params = None
        self.events.randomize_attachment = None

        # Keep the work area flat, retaining only the low peripheral hills.
        self.scene.terrain.heightfield = HeightfieldGeneratorCfg(
            recipe=FlatCfg() + AndMountainsInHorizonCfg(width=28, height_scale=0.4)
        )
