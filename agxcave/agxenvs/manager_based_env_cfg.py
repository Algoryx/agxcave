# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass

from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg

@configclass
class ManagerBasedEnvCfg:
    sim: SimulationCfg = SimulationCfg()

    # general settings
    decimation: int = MISSING

    # environment settings
    scene: InteractiveSceneCfg = MISSING
    observations: object = MISSING
    rewards: object = MISSING
    actions: object = MISSING
    terminations: object = MISSING
    costs: object | None = None
    events: object | None = None
    commands: object | None = None
    curriculums: object | None = None
    teleoperation: object | None = None
    seed: int | None = None

    def validate(self):
        assert self.scene is not None,        "scene cfg required"
        assert self.observations is not None, "observations cfg required"
        assert self.actions is not None,      "actions cfg required"
        assert self.rewards is not None,      "rewards cfg required"
        assert self.terminations is not None, "terminations cfg required"
        assert self.decimation >= 1,          "decimation must be ≥1"
