from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass

from agxcave.agxenvs.managers import TerminationTermCfg
from agxcave.agxenvs.sim import SimulationCfg
from agxcave.agxenvs.scene import InteractiveSceneCfg


@configclass
class TerminationsCfg(ConfigBase):
    max_steps: TerminationTermCfg = MISSING


@configclass
class ManagerBasedEnvCfg(ConfigBase):
    sim: SimulationCfg = SimulationCfg()

    # general settings
    decimation: int = MISSING

    # environment settings
    scene: InteractiveSceneCfg = MISSING
    observations: object = MISSING
    rewards: object = MISSING
    actions: object = MISSING
    terminations: TerminationsCfg = MISSING
    costs: object | None = None
    events: object | None = None
    commands: object | None = None
    curriculums: object | None = None
    teleoperation: object | None = None
    seed: int | None = None

    def play_mode(self) -> None:
        """Apply task-owned playback settings to this configuration in place.

        Playback callers invoke this after loading the environment configuration
        and before explicit playback overrides and environment construction.
        Override this method in a task config to adjust any configuration fields,
        including scene/terrain size, assets, observations, simulation settings,
        curricula, commands, rewards, and randomization. This runs before runtime
        objects exist, so construction uses the modified configuration.
        Call ``super().play_mode()`` in overrides.

        The default is a no-op: it neither freezes curricula nor changes noise,
        resets, or command sampling. A profile does not restore checkpoint state.
        Training, dataset collection, and ordinary environment construction do
        not invoke this hook.
        """

    def validate(self):
        assert self.scene is not None, "scene cfg required"
        assert self.observations is not None, "observations cfg required"
        assert self.actions is not None, "actions cfg required"
        assert self.rewards is not None, "rewards cfg required"
        assert self.terminations is not None, "terminations cfg required"
        assert self.decimation >= 1, "decimation must be ≥1"
        if self.scene.reset_relaxation.render_relaxation:
            assert not (self.sim.headless and self.sim.render_interval == 0), (
                "reset_relaxation.render_relaxation=True requires a graphics context: "
                "disable sim.headless or set sim.render_interval > 0."
            )
