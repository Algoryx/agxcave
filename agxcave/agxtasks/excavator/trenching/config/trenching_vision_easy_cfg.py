# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.excavator.trenching.config.trenching_vision_cfg import TrenchingVisionEnvCfg
from agxcave.agxenvs.terrains.artificial_terrains_cfg import FlatCfg
from agxcave.agxenvs.mdp.actions.actions_cfg import JointActionCfg



@configclass
class Action2DCfg:
    joint_actions = JointActionCfg(
        asset_name="robot",
        joint_names=("boom", "arm", "bucket_curl"),
        scale={"boom": 0.1, "arm": 0.1, "bucket_curl": 0.1},
        clip={"boom": (-0.5, 0.5), "arm": (-0.5, 0.5)},
    )


@configclass
class TrenchingVisionEasyEnvCfg(TrenchingVisionEnvCfg):
    '''
    Class that removes/overrides attributes from parent to make the task easier.
    '''

    # override action cfg
    actions: Action2DCfg = Action2DCfg()

    def __post_init__(self):
        self.terminations.base_motion = None
        self.terminations.bucket_height_above_soil = None

        # No domain randomization
        self.events.randomize_terrain_bulk_props = None
        self.events.randomize_tool_terrain_cm_params = None
        self.events.randomize_attachment = None

        # Make the terrain completely flat
        self.scene.terrain.artificial_terrains_cfg=FlatCfg()

        # Give render_mode any value, to get output if running
        # train.py without --headless
        self.sim.render_mode = "any_value_except_None"
