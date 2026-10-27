from collections import UserDict
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

pytest.importorskip("agx")

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.command_manager import CommandTerm
from agxcave.agxenvs.managers.curriculum_manager import CurriculumManager
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import (
    CommandTermCfg,
    CurriculumResult,
    CurriculumTermCfg,
    TerminationTermCfg,
)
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


def _return_curriculum_result(env: ManagerBasedEnv, result: CurriculumResult) -> CurriculumResult:
    return result


@pytest.mark.parametrize(
    ("result", "expected_logs", "expected_values"),
    [
        pytest.param(None, {}, None, id="none"),
        pytest.param(0.5, {"Curriculum/progress": 0.5}, [0.5], id="float"),
        pytest.param(2, {"Curriculum/progress": 2.0}, [2.0], id="integer"),
        pytest.param(torch.tensor(0.5), {"Curriculum/progress": 0.5}, [0.5], id="scalar-tensor"),
        pytest.param(torch.tensor([0.5]), {"Curriculum/progress": 0.5}, [0.5], id="one-element-vector"),
        pytest.param(torch.tensor([[0.5]]), {"Curriculum/progress": 0.5}, [0.5], id="one-element-matrix"),
        pytest.param(torch.tensor(2), {"Curriculum/progress": 2.0}, [2.0], id="integer-tensor"),
        pytest.param(torch.tensor(True), {"Curriculum/progress": 1.0}, [1.0], id="boolean-tensor"),
        pytest.param({}, {}, [], id="empty-dictionary"),
        pytest.param({"level": 0.5}, {"Curriculum/progress/level": 0.5}, [0.5], id="float-dictionary"),
        pytest.param(
            {"level": torch.tensor([0.5])},
            {"Curriculum/progress/level": 0.5},
            [0.5],
            id="tensor-dictionary",
        ),
        pytest.param(
            {"level": 0.5, "steps": torch.tensor(2)},
            {"Curriculum/progress/level": 0.5, "Curriculum/progress/steps": 2.0},
            [0.5, 2.0],
            id="mixed-dictionary-in-insertion-order",
        ),
        pytest.param(UserDict({"level": torch.tensor(0.5)}), {"Curriculum/progress/level": 0.5}, [0.5], id="mapping"),
    ],
)
def test_curriculum_results_produce_consistent_float_logs_and_display(
    env: ManagerBasedEnv,
    result: CurriculumResult,
    expected_logs: dict[str, float],
    expected_values: list[float] | None,
):
    manager = CurriculumManager(
        {"progress": CurriculumTermCfg(func=_return_curriculum_result, params={"result": result})}, env
    )
    assert manager.get_active_iterable_terms() == []
    assert manager.reset() == {}

    manager.compute()
    logs = manager.reset()
    display = manager.get_active_iterable_terms()

    assert logs == expected_logs
    assert display == ([] if expected_values is None else [("progress", expected_values)])
    assert all(isinstance(value, float) for value in logs.values())
    assert all(isinstance(value, float) for _, values in display for value in values)
    # Reset retains the last computed result; it does not execute curricula again.
    assert manager.reset() == expected_logs


@pytest.mark.parametrize(
    ("result", "error_type", "message"),
    [
        pytest.param(torch.tensor([0.5, 1.0]), ValueError, "'progress'.*exactly one element", id="multiple-elements"),
        pytest.param(torch.empty(0), ValueError, "'progress'.*exactly one element", id="empty-tensor"),
        pytest.param(
            {"level": torch.tensor([0.5, 1.0])},
            ValueError,
            "'progress/level'.*exactly one element",
            id="invalid-named-tensor",
        ),
        pytest.param(0.5 + 1j, TypeError, "'progress'.*real number", id="complex-number"),
        pytest.param(torch.tensor(0.5 + 1j), TypeError, "'progress'.*real", id="complex-tensor"),
        pytest.param("0.5", TypeError, "'progress'.*real number", id="string"),
        pytest.param([0.5], TypeError, "'progress'.*real number", id="list"),
        pytest.param({"level": {"nested": 0.5}}, TypeError, "'progress/level'.*real number", id="nested-dictionary"),
        pytest.param({"level": None}, TypeError, "'progress/level'.*real number", id="none-inside-dictionary"),
        pytest.param({1: 0.5}, TypeError, "'progress'.*keys must be strings", id="non-string-key"),
    ],
)
def test_curriculum_rejects_invalid_results_during_compute(
    env: ManagerBasedEnv, result: object, error_type: type[Exception], message: str
):
    # Deliberately bypass the declared return type to verify runtime errors.
    def invalid_result(env: ManagerBasedEnv) -> CurriculumResult:
        return cast(CurriculumResult, result)

    manager = CurriculumManager({"progress": CurriculumTermCfg(func=invalid_result)}, env)

    with pytest.raises(error_type, match=message):
        manager.compute()

    assert manager.get_active_iterable_terms() == []
    assert manager.reset() == {}


def test_curriculum_snapshots_tensors_and_replaces_previous_metrics(env: ManagerBasedEnv):
    level = torch.tensor(0.5)
    results: list[CurriculumResult] = [{"level": level}, {"new_level": level}, None]
    result_iterator = iter(results)

    def next_result(env: ManagerBasedEnv) -> CurriculumResult:
        return next(result_iterator)

    manager = CurriculumManager({"progress": CurriculumTermCfg(func=next_result)}, env)

    manager.compute()
    level.fill_(1.0)
    assert manager.reset() == {"Curriculum/progress/level": 0.5}
    assert manager.get_active_iterable_terms() == [("progress", [0.5])]

    manager.compute()
    assert manager.reset() == {"Curriculum/progress/new_level": 1.0}
    assert manager.get_active_iterable_terms() == [("progress", [1.0])]

    manager.compute()
    assert manager.reset() == {}
    assert manager.get_active_iterable_terms() == []


class _NoMetricCurriculum(ManagerTermBase):
    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.compute_count = 0
        self.reset_count = 0

    def __call__(self, env: ManagerBasedEnv) -> None:
        self.compute_count += 1

    def reset(self) -> None:
        self.reset_count += 1


def test_curriculum_returning_none_still_executes_and_resets(env: ManagerBasedEnv):
    manager = CurriculumManager({"progress": CurriculumTermCfg(func=_NoMetricCurriculum)}, env)
    term = manager.get_term("progress")
    assert isinstance(term, _NoMetricCurriculum)

    manager.compute()

    assert term.compute_count == 1
    assert manager.reset() == {}
    assert term.reset_count == 1
    assert manager.get_active_iterable_terms() == []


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
