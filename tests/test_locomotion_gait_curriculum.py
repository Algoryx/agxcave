from types import SimpleNamespace
from typing import cast

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.curriculum_manager import CurriculumManager
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import CurriculumTermCfg
from agxcave.agxtasks.locomotion.mdp.curriculums import WalkingCurriculum


class RecordingCurriculum(ManagerTermBase):
    """Stateful term used to verify the curriculum-manager lifecycle."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.compute_count = 0
        self.reset_count = 0

    def __call__(self, env: ManagerBasedEnv) -> dict[str, float]:
        self.compute_count += 1
        return {"compute_count": float(self.compute_count)}

    def reset(self) -> None:
        self.reset_count += 1


def test_curriculum_manager_lookup_returns_the_lifecycle_term():
    manager = CurriculumManager(
        {"walking": CurriculumTermCfg(func=RecordingCurriculum)},
        cast(ManagerBasedEnv, object()),
    )

    term = manager.get_term("walking")
    assert isinstance(term, RecordingCurriculum)

    manager.compute()
    assert term.compute_count == 1

    manager.reset()
    assert term.reset_count == 1


def test_walking_curriculum_reset_preserves_cycle_time():
    curriculum = WalkingCurriculum(
        cast(CurriculumTermCfg, SimpleNamespace()),
        cast(ManagerBasedEnv, SimpleNamespace()),
    )
    curriculum.cycle_time = 0.6

    curriculum.reset()

    assert curriculum.cycle_time == 0.6
    assert 0.0 <= curriculum.gait_phase_offset < 1.0


def test_locomotion_reset_observations_use_zero_step_without_reset_event(reset_env, monkeypatch):
    import numpy as np
    import torch
    from agxcave.agxtasks.locomotion.mdp.observations import gait_phase, stance_mask

    monkeypatch.setattr(np.random, "uniform", lambda low, high: 0.125)
    reset_env.curriculum_manager = CurriculumManager({"vel_prog": CurriculumTermCfg(func=WalkingCurriculum)}, reset_env)
    # Keep the real reset and gait-phase logic; command-range advancement is unrelated.
    monkeypatch.setattr(reset_env.curriculum_manager, "compute", lambda: None)
    curriculum = reset_env.curriculum_manager.get_term("vel_prog")
    assert isinstance(curriculum, WalkingCurriculum)
    curriculum.cycle_time = 0.6
    reset_env.event_manager = None

    class Observation:
        def reset(self):
            return {}

        def compute(self):
            return {"phase": gait_phase(reset_env), "stance": stance_mask(reset_env)}

    reset_env.observation_manager = Observation()
    for old_length in (37, 91):
        reset_env.step_count = old_length
        reset_env.episode_length_buf = torch.tensor(old_length)
        observations, _ = reset_env.reset()
        expected = torch.tensor([[np.sin(np.pi / 4), np.cos(np.pi / 4)]], dtype=torch.float32)
        assert torch.allclose(observations["phase"], expected)
        assert torch.equal(observations["stance"], torch.tensor([[1.0, 0.0]]))
        assert curriculum.cycle_time == 0.6
        assert reset_env.step_count == reset_env.episode_length_buf.item() == 0
        assert reset_env.total_step_count == 137
        assert reset_env._sim_step_count == 274


def test_locomotion_default_config_does_not_require_counter_reset_event():
    from agxcave.agxtasks.locomotion.config.unitree_h1.locomotion_cfg import LocomotionEnvCfg

    cfg = LocomotionEnvCfg()
    assert cfg.events is None
