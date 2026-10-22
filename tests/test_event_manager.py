from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

pytest.importorskip("agx")

from agxcave.agxenvs.managers.event_manager import EventManager
from agxcave.agxenvs.managers.manager_base import ManagerTermBase
from agxcave.agxenvs.managers.manager_term_cfg import EventTermCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass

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


def test_reset_calls_terms_and_collects_and_zeroes_metrics(env: Any):
    manager = EventManager(EventsCfg(), env)

    extras = manager.reset()

    assert calls == ["record", "metric_event"]
    # The empty list cannot be averaged and is skipped.
    assert extras == {"tensor": 2.0, "list": 3.0, "scalar": 5.0}
    metrics = cast(_MetricEvent, manager._term_cfgs[1].func).metrics
    assert all(isinstance(value, torch.Tensor) and torch.equal(value, torch.tensor(0.0)) for value in metrics.values())


def test_apply_forwards_reset_and_rejects_other_modes(env: Any):
    manager = EventManager(EventsCfg(), env)

    assert manager.apply("reset") == {"tensor": 2.0, "list": 3.0, "scalar": 5.0}
    assert calls == ["record", "metric_event"]
    with pytest.raises(ValueError, match="Unsupported mode"):
        manager.apply("interval")


def test_get_active_iterable_terms_is_empty(env: Any):
    # Reset events have no per-step values to show.
    manager = EventManager(EventsCfg(), env)

    assert manager.get_active_iterable_terms() == []
