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
    assert manager.get_active_iterable_terms() == []

    for count in (1, 2):
        manager.compute()
        assert term.compute_count == count
        assert manager.get_term("walking") is term
        assert manager.get_active_iterable_terms() == [("walking", [float(count)])]

        assert manager.reset() == {"Curriculum/walking/compute_count": float(count)}
        assert term.reset_count == count
        assert manager.get_term("walking") is term


def test_walking_curriculum_reset_preserves_cycle_time():
    curriculum = WalkingCurriculum(
        cast(CurriculumTermCfg, SimpleNamespace()),
        cast(ManagerBasedEnv, SimpleNamespace()),
    )
    curriculum.cycle_time = 0.6

    curriculum.reset()

    assert curriculum.cycle_time == 0.6
    assert 0.0 <= curriculum.gait_phase_offset < 1.0
