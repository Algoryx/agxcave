from collections.abc import Callable

import pytest

pytest.importorskip("agx")

import torch

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.utils.dict import update_class_from_dict


def _double(x: float) -> float:
    return 2.0 * x


def _triple(x: float) -> float:
    return 3.0 * x


@configclass
class ItemCfg(ConfigBase):
    weight: float = 1.0


@configclass
class ContainerCfg(ConfigBase):
    items: list[ItemCfg] = [ItemCfg(), ItemCfg()]
    values: list[float] = [0.0, 0.0]
    func: Callable[[float], float] = _double
    optional: float | None = 1.0
    indices: slice = slice(None)
    gains: torch.Tensor = torch.zeros(3)


def test_updates_plain_dict_and_adds_new_keys():
    obj = {"a": 1, "nested": {"b": 2}}

    update_class_from_dict(obj, {"a": 5, "nested": {"b": 3, "c": 4}, "new": 6})

    assert obj == {"a": 5, "nested": {"b": 3, "c": 4}, "new": 6}


def test_updates_list_of_nested_configs_in_place():
    cfg = ContainerCfg()
    first, second = cfg.items

    update_class_from_dict(cfg, {"items": [{"weight": 2.0}, {"weight": 3.0}]})

    assert cfg.items[0] is first
    assert cfg.items[1] is second
    assert [item.weight for item in cfg.items] == [2.0, 3.0]


def test_replaces_list_of_scalars():
    cfg = ContainerCfg()

    update_class_from_dict(cfg, {"values": [1.0, 2.0]})

    assert cfg.values == [1.0, 2.0]


def test_list_length_mismatch_raises_value_error():
    cfg = ContainerCfg()

    with pytest.raises(ValueError, match="/values"):
        update_class_from_dict(cfg, {"values": [1.0, 2.0, 3.0]})


def test_tensor_length_mismatch_raises_value_error():
    cfg = ContainerCfg()

    with pytest.raises(ValueError, match="/gains"):
        update_class_from_dict(cfg, {"gains": [1.0, 2.0]})


def test_resolves_callable_from_string():
    cfg = ContainerCfg()

    update_class_from_dict(cfg, {"func": f"{__name__}:_triple"})

    assert cfg.func is _triple


def test_accepts_none_value():
    cfg = ContainerCfg()

    update_class_from_dict(cfg, {"optional": None})

    assert cfg.optional is None


def test_accepts_slice_value():
    # play_sb3_impl converts slice strings in saved env.yaml back to slices before updating the config.
    cfg = ContainerCfg()

    update_class_from_dict(cfg, {"indices": slice(0, 2)})

    assert cfg.indices == slice(0, 2)


def test_invalid_key_in_list_element_reports_list_namespace():
    cfg = ContainerCfg()

    with pytest.raises(KeyError, match="/items/missing"):
        update_class_from_dict(cfg, {"items": [{"missing": 1.0}, {"weight": 2.0}]})
