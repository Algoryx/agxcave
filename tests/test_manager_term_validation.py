from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import pytest
import torch

pytest.importorskip("agx")

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers.curriculum_manager import CurriculumManager
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import CurriculumTermCfg, RewardTermCfg
from agxcave.agxenvs.managers.reward_manager import RewardManager


def _required(env: ManagerBasedEnv, increment: float) -> dict[str, float]:
    return {"increment": increment}


def _defaulted(env: ManagerBasedEnv, increment: float = 0.25) -> dict[str, float]:
    return {"increment": increment}


def _keyword_only(env: ManagerBasedEnv, *, increment: float) -> dict[str, float]:
    return {"increment": increment}


def _variadic(env: ManagerBasedEnv, *args: float, **kwargs: float) -> dict[str, float]:
    return {"increment": sum(args) + kwargs.get("increment", 0.25)}


def _positional_env(env: ManagerBasedEnv, /, increment: float = 0.25) -> dict[str, float]:
    return {"increment": increment}


def _positional_setting(env: ManagerBasedEnv, increment: float, /) -> dict[str, float]:
    return {"increment": increment}


def _no_env() -> dict[str, float]:
    return {"increment": 0.25}


class _RequiredCurriculum(ManagerTermBase):
    def __call__(self, env: ManagerBasedEnv, increment: float) -> dict[str, float]:
        return {"increment": increment}


class _DefaultedCurriculum(ManagerTermBase):
    def __call__(self, env: ManagerBasedEnv, increment: float = 0.25) -> dict[str, float]:
        return {"increment": increment}


class _KeywordOnlyCurriculum(ManagerTermBase):
    def __call__(self, env: ManagerBasedEnv, *, increment: float) -> dict[str, float]:
        return {"increment": increment}


class _VariadicCurriculum(ManagerTermBase):
    def __call__(self, env: ManagerBasedEnv, **kwargs: float) -> dict[str, float]:
        return {"increment": kwargs.get("increment", 0.25)}


class _UnsupportedTerm:
    def __init__(self, env: ManagerBasedEnv):
        raise AssertionError("Unsupported term constructors must not run")


@pytest.fixture
def env() -> ManagerBasedEnv:
    return cast(ManagerBasedEnv, SimpleNamespace(device="cpu"))


@pytest.mark.parametrize(
    ("term", "params", "expected"),
    [
        pytest.param(_required, {"increment": 0.5}, 0.5, id="required-function"),
        pytest.param(_RequiredCurriculum, {"increment": 0.5}, 0.5, id="required-class"),
        pytest.param(_defaulted, {}, 0.25, id="function-default"),
        pytest.param(_DefaultedCurriculum, {}, 0.25, id="class-default"),
        pytest.param(_defaulted, {"increment": 0.5}, 0.5, id="function-default-override"),
        pytest.param(_DefaultedCurriculum, {"increment": 0.5}, 0.5, id="class-default-override"),
        pytest.param(_keyword_only, {"increment": 0.5}, 0.5, id="keyword-only-function"),
        pytest.param(_KeywordOnlyCurriculum, {"increment": 0.5}, 0.5, id="keyword-only-class"),
        pytest.param(_variadic, {}, 0.25, id="function-variadics-empty"),
        pytest.param(_variadic, {"increment": 0.5}, 0.5, id="function-variadics-supplied"),
        pytest.param(_VariadicCurriculum, {}, 0.25, id="class-kwargs-empty"),
        pytest.param(_VariadicCurriculum, {"increment": 0.5}, 0.5, id="class-kwargs-supplied"),
        pytest.param(_positional_env, {}, 0.25, id="positional-only-env"),
    ],
)
def test_curriculum_validates_and_executes_supported_signatures(
    env: ManagerBasedEnv,
    term: Callable[..., dict[str, float]] | type[ManagerTermBase],
    params: dict[str, float],
    expected: float,
):
    cfg = CurriculumTermCfg(func=term, params=params)
    manager = CurriculumManager({"progress": cfg}, env)

    assert manager.active_terms == ["progress"]
    assert cfg.func is term
    assert cfg.params == params
    manager.compute()
    assert manager.reset() == {"Curriculum/progress/increment": expected}


@pytest.mark.parametrize(
    ("term", "params", "message"),
    [
        pytest.param(_required, {}, "missing.*'increment'", id="function-missing"),
        pytest.param(_RequiredCurriculum, {}, "missing.*'increment'", id="class-missing"),
        pytest.param(_keyword_only, {}, "missing.*'increment'", id="keyword-only-function"),
        pytest.param(_KeywordOnlyCurriculum, {}, "missing.*'increment'", id="keyword-only-class"),
        pytest.param(_defaulted, {"typo": 0.5}, "unexpected keyword argument 'typo'", id="function-unexpected"),
        pytest.param(_DefaultedCurriculum, {"typo": 0.5}, "unexpected keyword argument 'typo'", id="class-unexpected"),
        pytest.param(_defaulted, {"env": 0.5}, "multiple values for argument 'env'", id="duplicate-env"),
        pytest.param(
            _positional_setting,
            {"increment": 0.5},
            r"positional[- ]only",
            id="positional-only-setting-cannot-be-configured-by-keyword",
        ),
        pytest.param(_no_env, {}, "too many positional arguments", id="no-env-argument"),
    ],
)
def test_curriculum_rejects_invalid_arguments_during_construction(
    env: ManagerBasedEnv,
    term: Callable[..., dict[str, float]] | type[ManagerTermBase],
    params: dict[str, float],
    message: str,
):
    with pytest.raises(ValueError, match=f"Term 'progress'.*{message}") as error:
        CurriculumManager({"progress": CurriculumTermCfg(func=term, params=params)}, env)

    assert isinstance(error.value.__cause__, TypeError)


@pytest.mark.parametrize("from_string", [False, True], ids=["direct", "string"])
def test_curriculum_rejects_unsupported_classes(env: ManagerBasedEnv, from_string: bool):
    # Deliberately exercise runtime rejection of classes outside the declared type.
    term = cast(type[ManagerTermBase], _UnsupportedTerm)
    if from_string:
        term = cast(type[ManagerTermBase], f"{__name__}:_UnsupportedTerm")

    with pytest.raises(ValueError, match="Term 'progress' class must inherit from ManagerTermBase"):
        CurriculumManager({"progress": CurriculumTermCfg(func=term)}, env)


@pytest.mark.parametrize("name", ["_required", "_RequiredCurriculum"])
def test_curriculum_resolves_string_terms_before_validating(env: ManagerBasedEnv, name: str):
    # String callables are supported at runtime but not represented in CurriculumTermCfg.func's annotation.
    term = cast(Callable[..., dict[str, float]], f"{__name__}:{name}")
    cfg = CurriculumTermCfg(func=term, params={"increment": 0.5})
    manager = CurriculumManager({"progress": cfg}, env)

    manager.compute()

    assert manager.reset() == {"Curriculum/progress/increment": 0.5}
    assert cfg.func == f"{__name__}:{name}"


def test_curriculum_argument_validation_does_not_execute_term(env: ManagerBasedEnv):
    def must_not_run(env: ManagerBasedEnv, increment: float) -> dict[str, float]:
        raise AssertionError("Argument validation must not execute the curriculum")

    manager = CurriculumManager({"progress": CurriculumTermCfg(func=must_not_run, params={"increment": 0.5})}, env)

    assert manager.get_term("progress") is must_not_run
    assert manager.reset() == {}


class _ParameterizedReward(ManagerTermBase):
    def __call__(self, env: ManagerBasedEnv, *, scale: float, **kwargs: float) -> torch.Tensor:
        return torch.tensor(scale + kwargs.get("bonus", 0.0))


def test_reward_manager_rejects_missing_bound_keyword_argument(env: ManagerBasedEnv):
    with pytest.raises(ValueError, match="Term 'score'.*missing.*'scale'"):
        RewardManager(SimpleNamespace(score=RewardTermCfg(func=_ParameterizedReward, weight=1.0)), env)


def test_reward_manager_accepts_and_executes_keyword_arguments(env: ManagerBasedEnv):
    manager = RewardManager(
        SimpleNamespace(
            score=RewardTermCfg(func=_ParameterizedReward, weight=2.0, params={"scale": 0.5, "bonus": 0.25})
        ),
        env,
    )

    assert manager.active_terms == ["score"]
    assert manager.compute(dt=0.5) == 0.75
    assert manager.reset() == {"Episode_Reward/score": 0.75}
