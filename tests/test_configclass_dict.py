from dataclasses import fields

import pytest

pytest.importorskip("agx")

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@configclass
class NestedCfg(ConfigBase):
    amount: float = 1.0
    label: str = "nested"


@configclass
class ExampleCfg(ConfigBase):
    count: int = 1
    ratio: float = 0.5
    name: str = "default"
    pair: tuple[float, float] = (-1.0, 1.0)
    mapping: dict[str, float] = {"left": 1.0}
    nested: NestedCfg = NestedCfg()
    bounds: tuple[float, float] | dict[str, tuple[float, float]] = (-2.0, 2.0)


def test_configclass_preserves_lazily_stored_annotations():
    assert ExampleCfg.__annotations__["count"] is int
    assert [item.name for item in fields(ExampleCfg)] == [
        "count",
        "ratio",
        "name",
        "pair",
        "mapping",
        "nested",
        "bounds",
    ]


def test_from_dict_updates_scalar_fields_and_converts_list_to_tuple():
    cfg = ExampleCfg()

    cfg.from_dict(
        {
            "count": 3,
            "ratio": 0.25,
            "name": "updated",
            "pair": [2.0, 4.0],
        }
    )

    assert cfg.count == 3
    assert cfg.ratio == 0.25
    assert cfg.name == "updated"
    assert cfg.pair == (2.0, 4.0)
    assert isinstance(cfg.pair, tuple)


def test_from_dict_updates_nested_config_in_place():
    cfg = ExampleCfg()
    nested = cfg.nested

    cfg.from_dict({"nested": {"amount": 2.5}})

    assert cfg.nested is nested
    assert cfg.nested.amount == 2.5
    assert cfg.nested.label == "nested"


def test_from_dict_updates_existing_dict_and_allows_new_keys():
    cfg = ExampleCfg()
    mapping = cfg.mapping

    cfg.from_dict({"mapping": {"left": 2.0, "right": 3.0}})

    assert cfg.mapping is mapping
    assert cfg.mapping == {"left": 2.0, "right": 3.0}


def test_from_dict_allows_dict_replacement_for_tuple_default_union_field():
    cfg = ExampleCfg()

    cfg.from_dict({"bounds": {"joint_a": [-1.0, 1.0], "joint_b": [0.0, 2.0]}})

    assert cfg.bounds == {"joint_a": [-1.0, 1.0], "joint_b": [0.0, 2.0]}


def test_from_dict_unknown_config_key_raises_key_error():
    cfg = ExampleCfg()

    with pytest.raises(KeyError, match="/missing"):
        cfg.from_dict({"missing": 1})


def test_from_dict_wrong_scalar_type_raises_value_error():
    cfg = ExampleCfg()

    with pytest.raises(ValueError, match="/count"):
        cfg.from_dict({"count": "3"})


def test_from_dict_mapping_override_for_scalar_field_raises_value_error():
    cfg = ExampleCfg()

    with pytest.raises(ValueError, match="/count"):
        cfg.from_dict({"count": {"value": 3}})


def test_from_dict_wrong_tuple_length_raises_value_error():
    cfg = ExampleCfg()

    with pytest.raises(ValueError, match="/pair"):
        cfg.from_dict({"pair": [1.0, 2.0, 3.0]})


def test_from_dict_mapping_override_for_tuple_field_raises_value_error():
    cfg = ExampleCfg()

    with pytest.raises(ValueError, match="/pair"):
        cfg.from_dict({"pair": {"low": -1.0, "high": 1.0}})


def test_from_dict_invalid_nested_key_reports_nested_namespace():
    cfg = ExampleCfg()

    with pytest.raises(KeyError, match="/nested/missing"):
        cfg.from_dict({"nested": {"missing": 1.0}})


@configclass
class OptionalScalarCfg(ConfigBase):
    duration: float | None = None


@pytest.mark.parametrize("duration", ["0.1", True])
def test_from_dict_rejects_wrong_optional_scalar_type(duration: object):
    cfg = OptionalScalarCfg()
    with pytest.raises(ValueError, match="/duration"):
        cfg.from_dict({"duration": duration})


@pytest.mark.parametrize("first,second", [(0, 0.1), (0.1, 0)])
def test_from_dict_optional_float_allows_subsequent_numeric_overrides(first: float, second: float):
    cfg = OptionalScalarCfg()
    cfg.from_dict({"duration": first})
    cfg.from_dict({"duration": second})
    assert cfg.duration == second
