from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

pytest.importorskip("agx")

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers import EventManager, EventTermCfg
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


class RecordingEvent(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.metrics: dict[str, torch.Tensor] = {"applications": torch.tensor(5.0)}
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


def test_get_term_cfg_exposes_parameters_used_by_the_active_event():
    manager, env = make_manager()
    manager.get_term_cfg("first").params["label"] = "updated"

    manager.apply("reset")

    assert env.calls == ["updated", "second"]
    with pytest.raises(ValueError, match="Reset event 'missing' not found"):
        manager.get_term_cfg("missing")


@pytest.mark.parametrize("mode", ["pre_reset", "interval"])
def test_event_manager_rejects_unsupported_modes(mode):
    manager, env = make_manager()
    with pytest.raises(ValueError, match="Unsupported mode"):
        manager.apply(mode)
    assert env.calls == []


calls: list[str] = []


def _record_reset(env: Any, label: str) -> None:
    calls.append(label)


class _MetricEvent(ManagerTermBase):
    def __init__(self, cfg: object, env: Any):
        super().__init__(cfg, env)
        self.metrics = {
            "tensor": torch.tensor([1.0, 3.0]),
            "list": [2.0, 4.0],
            "scalar": 5.0,
            "empty": [],
        }

    def __call__(self, env: Any) -> None:
        calls.append("metric_event")


@configclass
class EventsCfg(ConfigBase):
    record: EventTermCfg = EventTermCfg(func=_record_reset, mode="reset", params={"label": "record"})
    metric_event: EventTermCfg = EventTermCfg(func=cast(Any, _MetricEvent), mode="reset")
    disabled: EventTermCfg | None = None


@configclass
class IntervalEventsCfg(ConfigBase):
    interval: EventTermCfg = EventTermCfg(func=_record_reset, mode="interval", params={"label": "interval"})


@pytest.fixture
def env() -> Any:
    calls.clear()
    return cast(Any, SimpleNamespace(device="cpu"))


def test_prepare_terms_skips_none_and_instantiates_class_terms(env: Any):
    manager = EventManager(EventsCfg(), env)

    assert manager.active_terms == ["record", "metric_event"]
    assert isinstance(manager._term_cfgs[1].func, _MetricEvent)
    assert manager._class_term_cfgs == [manager._term_cfgs[1]]


def test_non_reset_mode_raises_value_error(env: Any):
    with pytest.raises(ValueError, match="only 'reset' is allowed"):
        EventManager(IntervalEventsCfg(), env)


def test_reset_collects_and_zeroes_metrics_without_applying_terms(env: Any):
    manager = EventManager(EventsCfg(), env)

    extras = manager.reset()

    assert calls == []
    # The empty list cannot be averaged and is skipped.
    assert extras == {"tensor": 2.0, "list": 3.0, "scalar": 5.0}
    metrics = cast(_MetricEvent, manager._term_cfgs[1].func).metrics
    assert all(isinstance(value, torch.Tensor) and torch.equal(value, torch.tensor(0.0)) for value in metrics.values())


def test_apply_executes_terms_preserves_metrics_and_rejects_other_modes(env: Any):
    manager = EventManager(EventsCfg(), env)

    assert manager.apply("reset") is None
    metrics = cast(_MetricEvent, manager._term_cfgs[1].func).metrics
    tensor_metric = metrics["tensor"]
    assert isinstance(tensor_metric, torch.Tensor)
    assert torch.equal(tensor_metric, torch.tensor([1.0, 3.0]))
    assert metrics["list"] == [2.0, 4.0]
    assert metrics["scalar"] == 5.0
    assert metrics["empty"] == []
    assert calls == ["record", "metric_event"]
    with pytest.raises(ValueError, match="Unsupported mode"):
        manager.apply("interval")


def test_get_active_iterable_terms_is_empty(env: Any):
    # Reset events have no per-step values to show.
    manager = EventManager(EventsCfg(), env)

    assert manager.get_active_iterable_terms() == []
