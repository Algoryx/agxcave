from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

pytest.importorskip("agx")

from agxcave.agxenvs.managers.command_manager import CommandTerm
from agxcave.agxenvs.managers.curriculum_manager import CurriculumManager
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import CommandTermCfg, CurriculumTermCfg, TerminationTermCfg
from agxcave.agxenvs.managers.termination_manager import TerminationManager
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@pytest.fixture
def env() -> Any:
    return cast(Any, SimpleNamespace(device="cpu"))


# ---------------------------------------------------------------------------
# CurriculumManager
# ---------------------------------------------------------------------------


def _level_curriculum(env: Any, env_ids: Any = None, level: float = 1.0) -> float:
    return level


class _StagedCurriculum(ManagerTermBase):
    def __init__(self, cfg: object, env: Any):
        super().__init__(cfg, env)
        self.stage = torch.tensor(2.0)
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def __call__(self, env: Any) -> dict[str, torch.Tensor]:
        return {"stage": self.stage}


@configclass
class CurriculaCfg(ConfigBase):
    level: CurriculumTermCfg = CurriculumTermCfg(func=_level_curriculum, params={"level": 0.5})
    staged: CurriculumTermCfg = CurriculumTermCfg(func=_StagedCurriculum)


def test_curriculum_compute_stores_term_states_and_reset_logs_them(env: Any):
    manager = CurriculumManager(CurriculaCfg(), env)

    manager.compute()

    assert manager.reset() == {"Curriculum/level": 0.5, "Curriculum/staged/stage": 2.0}


def test_curriculum_reset_resets_class_terms(env: Any):
    manager = CurriculumManager(CurriculaCfg(), env)
    staged = cast(_StagedCurriculum, manager.get_term("staged"))

    manager.reset()

    assert staged.reset_count == 1


# ---------------------------------------------------------------------------
# TerminationManager
# ---------------------------------------------------------------------------


def _always_done(env: Any) -> torch.Tensor:
    return torch.tensor(True)


class _CountingTermination(ManagerTermBase):
    def __init__(self, cfg: object, env: Any):
        super().__init__(cfg, env)
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def __call__(self, env: Any) -> torch.Tensor:
        return torch.tensor(False)


@configclass
class TerminationsCfg(ConfigBase):
    done: TerminationTermCfg = TerminationTermCfg(func=_always_done)
    counting: TerminationTermCfg = TerminationTermCfg(func=cast(Any, _CountingTermination), time_out=True)


def test_termination_compute_and_reset_report_flags(env: Any):
    manager = TerminationManager(TerminationsCfg(), env)

    assert manager.compute() is True
    assert manager.terminated is True
    assert manager.time_outs is False

    assert manager.reset() == {"Episode_Termination/done": 1, "Episode_Termination/counting": 0}
    assert manager.dones is False


def test_termination_reset_resets_class_terms(env: Any):
    manager = TerminationManager(TerminationsCfg(), env)
    counting = cast(_CountingTermination, manager.get_term_cfg("counting").func)

    manager.reset()

    assert counting.reset_count == 1


# ---------------------------------------------------------------------------
# CommandTerm
# ---------------------------------------------------------------------------


class _ConstantCommand(CommandTerm):
    def _resample(self):
        self._apply_command(torch.tensor([1.0, 2.0, 3.0]))

    def _update_metrics(self):
        self.metrics["norm"] = self.command.norm()


def test_command_term_compute_updates_metrics(env: Any):
    term = _ConstantCommand(CommandTermCfg(class_type=_ConstantCommand), env)

    term.compute(dt=0.01)

    assert term.metrics["norm"].item() == pytest.approx(torch.tensor([1.0, 2.0, 3.0]).norm().item())
