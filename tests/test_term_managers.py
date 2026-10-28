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
    RewardTermCfg,
    TerminationTermCfg,
)
from agxcave.agxenvs.managers.reward_manager import RewardManager
from agxcave.agxenvs.managers.termination_manager import TerminationManager
from agxcave.agxenvs.mdp.curriculums import DifficultyCurriculum, modify_reward_weight
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@pytest.fixture
def env() -> Any:
    return cast(Any, SimpleNamespace(device="cpu"))


# ---------------------------------------------------------------------------
# CurriculumManager
# ---------------------------------------------------------------------------


def _level_curriculum(env: Any, level: float = 1.0) -> dict[str, float]:
    return {"value": level}


class _StagedCurriculum(ManagerTermBase):
    def __init__(self, cfg: object, env: Any):
        super().__init__(cfg, env)
        self.stage = torch.tensor(2.0)
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1

    def __call__(self, env: Any) -> dict[str, float]:
        return {"stage": float(self.stage.item())}


@configclass
class CurriculaCfg(ConfigBase):
    level: CurriculumTermCfg = CurriculumTermCfg(func=_level_curriculum, params={"level": 0.5})
    staged: CurriculumTermCfg = CurriculumTermCfg(func=_StagedCurriculum)


def test_curriculum_compute_stores_term_states_and_reset_logs_them(env: Any):
    manager = CurriculumManager(CurriculaCfg(), env)

    manager.compute()

    assert manager.reset() == {"Curriculum/level/value": 0.5, "Curriculum/staged/stage": 2.0}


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
        pytest.param({}, {}, None, id="empty-dictionary"),
        pytest.param({"level": 0.5}, {"Curriculum/progress/level": 0.5}, [0.5], id="float-dictionary"),
        pytest.param(
            {"level": 0.5, "steps": 2.0},
            {"Curriculum/progress/level": 0.5, "Curriculum/progress/steps": 2.0},
            [0.5, 2.0],
            id="named-metrics-in-insertion-order",
        ),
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


def test_curriculum_copies_and_replaces_previous_metrics(env: ManagerBasedEnv):
    metrics = {"level": 0.5}
    results: list[CurriculumResult] = [metrics, {"new_level": 1.0}, None]
    result_iterator = iter(results)

    def next_result(env: ManagerBasedEnv) -> CurriculumResult:
        return next(result_iterator)

    manager = CurriculumManager({"progress": CurriculumTermCfg(func=next_result)}, env)

    manager.compute()
    metrics["level"] = 1.0
    assert manager.reset() == {"Curriculum/progress/level": 0.5}
    assert manager.get_active_iterable_terms() == [("progress", [0.5])]

    manager.compute()
    assert manager.reset() == {"Curriculum/progress/new_level": 1.0}
    assert manager.get_active_iterable_terms() == [("progress", [1.0])]

    manager.compute()
    assert manager.reset() == {}
    assert manager.get_active_iterable_terms() == []


def test_curriculum_term_converts_tensors_before_returning_metrics(env: ManagerBasedEnv):
    level = torch.tensor(0.5)

    def report_level(env: ManagerBasedEnv) -> dict[str, float]:
        return {"level": float(level.item())}

    manager = CurriculumManager({"progress": CurriculumTermCfg(func=report_level)}, env)

    manager.compute()
    level.fill_(1.0)
    assert manager.reset() == {"Curriculum/progress/level": 0.5}

    manager.compute()
    logs = manager.reset()
    assert logs == {"Curriculum/progress/level": 1.0}
    assert isinstance(logs["Curriculum/progress/level"], float)


@pytest.mark.parametrize(("steps", "expected_weight"), [(0, 1.0), (10, 1.0), (11, 0.25)])
def test_reward_weight_curriculum_returns_named_float_metric(steps: int, expected_weight: float):
    env = cast(ManagerBasedEnv, SimpleNamespace(device="cpu", total_step_count=steps))

    def reward(env: ManagerBasedEnv) -> torch.Tensor:
        return torch.tensor(1.0)

    env.reward_manager = RewardManager(SimpleNamespace(score=RewardTermCfg(func=reward, weight=1.0)), env)
    manager = CurriculumManager(
        {
            "weight_schedule": CurriculumTermCfg(
                func=modify_reward_weight, params={"term_name": "score", "weight": 0.25, "num_steps": 10}
            )
        },
        env,
    )

    manager.compute()

    assert env.reward_manager.get_term_cfg("score").weight == expected_weight
    assert manager.reset() == {"Curriculum/weight_schedule/weight": expected_weight}
    assert manager.get_active_iterable_terms() == [("weight_schedule", [expected_weight])]


def test_difficulty_curriculum_returns_plain_float_metric(env: ManagerBasedEnv):
    env.extras = {}
    manager = CurriculumManager(
        {"progress": CurriculumTermCfg(func=DifficultyCurriculum, params={"difficulty": 0.4})}, env
    )

    manager.compute()
    logs = manager.reset()

    assert logs == {"Curriculum/progress/difficulty": 0.4}
    assert isinstance(logs["Curriculum/progress/difficulty"], float)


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
