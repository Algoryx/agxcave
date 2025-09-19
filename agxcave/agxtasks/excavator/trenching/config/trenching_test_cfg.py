from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxtasks.excavator.trenching.config.trenching_easy_cfg import TrenchingEasyEnvCfg


@configclass
class TrenchingTestEnvCfg(TrenchingEasyEnvCfg):
    '''
    Class that removes some disturbing terminations to make manual digging easier
    '''
    def __post_init__(self):
        self.actions.bucket_rot = None
        self.actions.bucket_tilt = None
        self.events.randomize_terrain_bulk_props = None
        self.events.randomize_tool_terrain_cm_params = None
        self.terminations.base_motion = None
        self.terminations.bucket_height_above_soil = None
