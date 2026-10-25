from collections.abc import Callable
from typing import Literal, Optional, cast

import pytest
import yaml

pytest.importorskip("agx")

import torch

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass
from agxcave.agxenvs.utils.dict import update_class_from_dict


type OptionalRatio = float | None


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


@configclass
class UnsetScalarCfg(ConfigBase):
    count: int | None = None
    required_count: int = MISSING
    ratio: "float | None" = None
    enabled: Optional[bool] = None
    label: str | None = None
    mode: Literal["position", "pose"] = MISSING
    empty: None = None


@configclass
class ScalarCfg(ConfigBase):
    value: int | str = 1
    mode: Literal["position", "pose"] = "position"
    required_count: int = 1


@configclass
class FloatScalarCfg(ConfigBase):
    ratio: float = 1.0
    optional_ratio: float | None = 1.0
    unset_ratio: Optional[float] = None
    union_ratio: float | str = "initial"


@pytest.mark.parametrize("field", ["ratio", "optional_ratio", "unset_ratio", "union_ratio"])
@pytest.mark.parametrize("value", [0, 1, 1.25])
def test_float_fields_accept_numbers_without_coercion(field, value):
    cfg = FloatScalarCfg()

    cfg.from_dict({field: value})

    updated = cfg.to_dict()[field]
    assert updated == value
    assert type(updated) is type(value)


@pytest.mark.parametrize("field", ["ratio", "optional_ratio", "unset_ratio"])
@pytest.mark.parametrize("value", [True, False, "1", "1.25"])
def test_float_fields_reject_booleans_and_strings(field, value):
    cfg = FloatScalarCfg()

    with pytest.raises(ValueError, match=f"/{field}"):
        cfg.from_dict({field: value})


@pytest.mark.parametrize("value", [True, False, None])
def test_float_union_rejects_values_outside_declared_members(value):
    cfg = FloatScalarCfg()

    with pytest.raises(ValueError, match="/union_ratio"):
        cfg.from_dict({"union_ratio": value})


def test_float_union_accepts_explicit_string_member():
    cfg = FloatScalarCfg(union_ratio=1.0)

    cfg.from_dict({"union_ratio": "updated"})

    assert cfg.union_ratio == "updated"


@pytest.mark.parametrize("field", ["optional_ratio", "unset_ratio"])
def test_optional_float_fields_can_be_set_cleared_and_set_again(field):
    cfg = FloatScalarCfg()

    for value in [1, None, 0.5, None]:
        cfg.from_dict({field: value})
        assert cfg.to_dict()[field] == value


def test_required_float_field_rejects_none():
    cfg = FloatScalarCfg()

    with pytest.raises(ValueError, match="/ratio"):
        cfg.from_dict({"ratio": None})


@pytest.mark.parametrize("value", [True, False])
def test_numeric_unions_accept_explicit_bool_members(value):
    @configclass
    class BoolUnionCfg(ConfigBase):
        count: int | bool = 1
        ratio: float | bool = 1.0

    cfg = BoolUnionCfg()
    cfg.from_dict({"count": value, "ratio": value})

    assert cfg.count is value
    assert cfg.ratio is value


@pytest.mark.parametrize("value", [1, 1.25, None])
def test_scalar_type_alias_accepts_its_declared_members(value):
    @configclass
    class AliasCfg(ConfigBase):
        ratio: OptionalRatio = None

    cfg = AliasCfg()
    cfg.from_dict({"ratio": value})

    assert cfg.ratio == value
    assert type(cfg.ratio) is type(value)


@pytest.mark.parametrize("value", [True, False, "1"])
def test_scalar_type_alias_rejects_values_outside_its_declared_members(value):
    @configclass
    class AliasCfg(ConfigBase):
        ratio: OptionalRatio = None

    cfg = AliasCfg()
    with pytest.raises(ValueError, match="/ratio"):
        cfg.from_dict({"ratio": value})


@pytest.mark.parametrize("field", ["count", "required_count"])
def test_yaml_integer_updates_accept_integers(field):
    cfg = UnsetScalarCfg()

    cfg.from_dict(yaml.safe_load(f"{field}: 1"))

    assert cfg.to_dict()[field] == 1
    assert type(cfg.to_dict()[field]) is int


@pytest.mark.parametrize("field", ["count", "required_count"])
@pytest.mark.parametrize("scalar", ["1.0", "1.5", "true", "false", '"1"'])
def test_yaml_integer_updates_reject_floats_booleans_and_strings(field, scalar):
    cfg = UnsetScalarCfg()

    with pytest.raises(ValueError, match=f"/{field}"):
        cfg.from_dict(yaml.safe_load(f"{field}: {scalar}"))


@pytest.mark.parametrize(("initial", "updated"), [(1, "hello"), ("hello", 2)])
def test_scalar_union_accepts_transitions_between_declared_types(initial, updated):
    cfg = ScalarCfg(value=initial)

    cfg.from_dict({"value": updated})

    assert cfg.value == updated


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("value", 1.5),
        ("value", True),
        ("value", False),
        ("required_count", 1.0),
        ("required_count", True),
        ("required_count", False),
        ("required_count", "1"),
        ("required_count", None),
        ("mode", "invalid"),
    ],
)
def test_populated_scalar_fields_reject_values_outside_their_annotations(field, value):
    cfg = ScalarCfg()

    with pytest.raises(ValueError, match=f"/{field}"):
        cfg.from_dict({field: value})


def test_scalar_literal_accepts_another_declared_value():
    cfg = ScalarCfg()

    cfg.from_dict({"mode": "pose"})

    assert cfg.mode == "pose"


@pytest.mark.parametrize("value", [2, None])
def test_incorrect_default_type_does_not_override_scalar_annotation(value):
    class InvalidDefaultCfg:
        # Deliberately inconsistent default: validation must trust the annotation.
        value: str = cast(str, 1)

    cfg = InvalidDefaultCfg()
    with pytest.raises(ValueError, match="/value"):
        update_class_from_dict(cfg, {"value": value})

    update_class_from_dict(cfg, {"value": "hello"})
    assert cfg.value == "hello"


def test_populated_scalar_uses_inherited_string_annotation():
    class InheritedCfg:
        value: "int | str" = 1

    class ChildCfg(InheritedCfg):
        pass

    cfg = ChildCfg()
    update_class_from_dict(cfg, {"value": "hello"})

    assert cfg.value == "hello"


@pytest.mark.parametrize("unresolved", [False, True])
def test_unavailable_scalar_annotation_falls_back_to_current_value_type(unresolved):
    class UnannotatedCfg:
        value = 1

    if unresolved:
        UnannotatedCfg.__annotations__ = {"value": "UnavailableType"}

    cfg = UnannotatedCfg()
    update_class_from_dict(cfg, {"value": 2})
    assert cfg.value == 2

    with pytest.raises(ValueError, match="/value"):
        update_class_from_dict(cfg, {"value": "hello"})

    update_class_from_dict(cfg, {"value": None})
    assert cfg.value is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("count", 4),
        ("required_count", 4),
        ("ratio", 0.5),
        ("enabled", True),
        ("label", "updated"),
        ("mode", "pose"),
        ("empty", None),
    ],
)
def test_unset_scalar_fields_accept_values_matching_their_annotations(field, value):
    cfg = UnsetScalarCfg()

    cfg.from_dict({field: value})

    assert cfg.to_dict()[field] == value


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("count", "4"),
        ("count", 1.5),
        ("required_count", "4"),
        ("required_count", None),
        ("ratio", "0.5"),
        ("enabled", 1),
        ("label", 4),
        ("mode", "invalid"),
        ("empty", 4),
    ],
)
def test_unset_scalar_fields_reject_values_outside_their_annotations(field, value):
    cfg = UnsetScalarCfg()

    with pytest.raises(ValueError, match=f"/{field}"):
        cfg.from_dict({field: value})


def test_optional_scalar_can_be_set_cleared_and_set_again():
    cfg = UnsetScalarCfg()

    for value in [4, None, 2, None]:
        cfg.from_dict({"count": value})
        assert cfg.count == value


def test_unset_scalar_uses_inherited_annotation():
    class InheritedCfg:
        count: int | None = None

    class ChildCfg(InheritedCfg):
        pass

    cfg = ChildCfg()
    update_class_from_dict(cfg, {"count": 4})

    assert cfg.count == 4


def test_unresolvable_annotation_does_not_break_other_unset_fields():
    class UnresolvedConfig:
        pass

    class ForwardRefCfg:
        unrelated: "UnresolvedConfig | None" = None
        count: "int | None" = None

    cfg = ForwardRefCfg()
    update_class_from_dict(cfg, {"count": 4})

    assert cfg.count == 4


def test_unannotated_none_field_preserves_existing_validation():
    class UnannotatedCfg:
        count = None

    cfg = UnannotatedCfg()
    update_class_from_dict(cfg, {"count": None})
    with pytest.raises(ValueError, match="/count"):
        update_class_from_dict(cfg, {"count": 4})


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
    # play_sb3_cli converts slice strings in saved env.yaml back to slices before updating the config.
    cfg = ContainerCfg()

    update_class_from_dict(cfg, {"indices": slice(0, 2)})

    assert cfg.indices == slice(0, 2)


def test_invalid_key_in_list_element_reports_list_namespace():
    cfg = ContainerCfg()

    with pytest.raises(KeyError, match="/items/missing"):
        update_class_from_dict(cfg, {"items": [{"missing": 1.0}, {"weight": 2.0}]})
