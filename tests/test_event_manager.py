from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers import EventManager, EventTermCfg
from agxcave.agxenvs.managers.manager_base import ManagerTermBase


class RecordingEvent(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.metrics = {"applications": torch.tensor(5.0)}
        self.application_count = 0
        self.reset_count = 0

    def __call__(self, env, label):
        self.application_count += 1
        self.metrics["applications"] += 1
        env.calls.append(label)

    def reset(self):
        self.reset_count += 1


def make_manager():
    env = SimpleNamespace(device="cpu", calls=[])
    cfg = SimpleNamespace(
        first=EventTermCfg(func=cast(Callable[..., None], RecordingEvent), mode="reset", params={"label": "first"}),
        second=EventTermCfg(func=cast(Callable[..., None], RecordingEvent), mode="reset", params={"label": "second"}),
    )
    manager = EventManager(cfg, cast(ManagerBasedEnv, env))
    return manager, env


def test_event_manager_reset_cleans_state_without_applying_events():
    manager, env = make_manager()
    terms = [cast(RecordingEvent, cfg.func) for cfg in manager._class_term_cfgs]

    info = manager.reset()

    assert env.calls == []
    assert info == {"applications": 5.0}
    for term in terms:
        assert term.application_count == 0
        assert term.reset_count == 1
        assert term.metrics["applications"].item() == 0.0


def test_event_manager_apply_executes_terms_once_in_configuration_order():
    manager, env = make_manager()
    for _ in range(2):
        manager.apply("reset")

    assert manager.active_terms == ["first", "second"]
    assert env.calls == ["first", "second", "first", "second"]
    for cfg in manager._class_term_cfgs:
        term = cast(RecordingEvent, cfg.func)
        assert term.application_count == 2
        assert term.reset_count == 0
        assert term.metrics["applications"].item() == 7.0


@pytest.mark.parametrize("mode", ["pre_reset", "interval"])
def test_event_manager_rejects_unsupported_modes(mode):
    manager, env = make_manager()
    with pytest.raises(ValueError, match="Unsupported mode"):
        manager.apply(mode)
    assert env.calls == []
