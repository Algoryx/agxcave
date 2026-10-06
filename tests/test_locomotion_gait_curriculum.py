from types import SimpleNamespace
from typing import cast

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.curriculum_manager import CurriculumManager
from agxcave.agxenvs.managers.manager_term_cfg import CurriculumTermCfg
from agxcave.agxtasks.locomotion.mdp.curriculums import WalkingCurriculum


def _walking_term(_env):
    return None


def test_curriculum_manager_returns_named_term():
    manager = object.__new__(CurriculumManager)
    manager._terms = {"walking": _walking_term}

    assert manager.get_term("walking") is _walking_term


def test_walking_curriculum_reset_preserves_cycle_time():
    curriculum = WalkingCurriculum(
        cast(CurriculumTermCfg, SimpleNamespace()),
        cast(ManagerBasedEnv, SimpleNamespace()),
    )
    curriculum.cycle_time = 0.6

    curriculum.reset()

    assert curriculum.cycle_time == 0.6
    assert 0.0 <= curriculum.gait_phase_offset < 1.0
