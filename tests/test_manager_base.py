from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("agx")

from agxcave.agxenvs.managers.manager_base import ManagerBase, ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import ManagerTermBaseCfg


def _function_term(env: Any, scale: float) -> float:
    return scale


class _ClassTerm(ManagerTermBase):
    def __call__(self, env: Any, scale: float) -> float:
        return scale


class _NotATermManager(ManagerBase):
    @property
    def active_terms(self) -> list[str]:
        return []

    def get_active_iterable_terms(self):
        return []

    def _prepare_terms(self):
        pass


class _Manager(_NotATermManager):
    pass


@pytest.fixture
def manager() -> _Manager:
    return _Manager(None, cast(Any, SimpleNamespace(device="cpu")))


def test_resolves_function_term_from_string(manager: _Manager):
    term_cfg = ManagerTermBaseCfg(func=cast(Any, f"{__name__}:_function_term"), params={"scale": 2.0})

    manager._resolve_common_term_cfg("term", term_cfg)

    assert term_cfg.func is _function_term


def test_instantiates_class_term_with_cfg_and_env(manager: _Manager):
    term_cfg = ManagerTermBaseCfg(func=_ClassTerm, params={"scale": 2.0})

    manager._resolve_common_term_cfg("term", term_cfg)

    assert isinstance(term_cfg.func, _ClassTerm)
    assert term_cfg.func.cfg is term_cfg
    assert term_cfg.func._env is manager._env


def test_missing_params_raise_value_error(manager: _Manager):
    term_cfg = ManagerTermBaseCfg(func=_function_term)

    with pytest.raises(ValueError, match="Term 'term'.*missing a required argument: 'scale'"):
        manager._resolve_common_term_cfg("term", term_cfg)


def test_manager_class_as_term_raises_value_error(manager: _Manager):
    term_cfg = ManagerTermBaseCfg(func=_NotATermManager)

    with pytest.raises(ValueError):
        manager._resolve_common_term_cfg("term", term_cfg)


def test_non_cfg_raises_type_error(manager: _Manager):
    with pytest.raises(TypeError, match="not ManagerTermBaseCfg"):
        manager._resolve_common_term_cfg("term", cast(Any, SimpleNamespace(func=_function_term)))
