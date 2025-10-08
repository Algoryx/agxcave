# Viktor Wiberg | viktor.wiberg@algoryx.com

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.excavator.trenching.config.trenching_cfg import TrenchingEnvCfg


@configclass
class TrenchingEasyEnvCfg(TrenchingEnvCfg):
    '''
    Class that removes attributes from parent to make the task easier.
    '''
    def __post_init__(self):
        self.actions.bucket_rot = None
        self.actions.bucket_tilt = None
        # self.events.randomize_terrain_bulk_props = None
        # self.events.randomize_tool_terrain_cm_params = None

        # Give render_mode any value, to get output if running
        # train.py without --headless
        self.sim.render_mode = "any_value_except_None"
