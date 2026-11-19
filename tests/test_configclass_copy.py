from dataclasses import fields
from typing import Self, assert_type

import pytest
import torch

pytest.importorskip("agx")

from agxcave.agxenvs.assets.articulation_cfg import ArticulationCfg
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.utils.dict import class_to_dict


@configclass
class NestedCfg(ConfigBase):
    labels: list[str] = ["original"]


@configclass
class CopyCfg(ConfigBase):
    count: int = 1
    values: list[int] = [1, 2]
    mapping: dict[str, list[int]] = {"left": [3]}
    nested: NestedCfg = NestedCfg()


@configclass
class ChildCfg(CopyCfg):
    label: str = "child"


def test_construction_and_copy_do_not_evaluate_local_or_inherited_properties():
    @configclass
    class WithProperty(ConfigBase):
        @property
        def derived(self):
            raise AssertionError("Construction and copy must not evaluate properties")

    @configclass
    class Derived(WithProperty):
        label: str = "child"

    for cfg_type in (WithProperty, Derived):
        original = cfg_type()
        copied = original.copy()
        assert type(copied) is cfg_type
        assert copied is not original
        assert copied == original


def test_copy_preserves_values_and_concrete_type():
    original = CopyCfg(count=7)

    copied = original.copy()

    assert_type(copied, CopyCfg)
    assert type(copied) is CopyCfg
    assert copied is not original
    assert copied == original


def test_copy_isolates_mutable_members_and_nested_configs():
    original = CopyCfg()

    copied = original.copy()
    copied.values.append(4)
    copied.mapping["left"].append(5)
    copied.nested.labels.append("copied")

    assert original.values == [1, 2]
    assert original.mapping == {"left": [3]}
    assert original.nested.labels == ["original"]
    assert copied.nested is not original.nested


def test_subclass_copy_inherits_the_method_and_preserves_subclass_fields():
    original = ChildCfg(count=7, label="configured")

    copied = original.copy()

    assert_type(copied, ChildCfg)
    assert_type(original.copy().label, str)
    assert type(copied) is ChildCfg
    assert copied is not original
    assert copied == original
    assert copied.label == "configured"
    assert CopyCfg.copy is ConfigBase.copy
    assert ChildCfg.copy is ConfigBase.copy
    assert "copy" not in vars(CopyCfg)
    assert "copy" not in vars(ChildCfg)


def test_copy_runs_post_init_without_running_validation():
    events: list[tuple[str, int]] = []

    @configclass
    class HookCfg(ConfigBase):
        count: int = 1

        def __post_init__(self):
            events.append(("post_init", self.count))
            if self.count < 0:
                raise ValueError("negative count")

        def validate(self):
            events.append(("validate", self.count))

    original = HookCfg(count=3)
    events.clear()

    copied = original.copy()

    assert copied.count == 3
    assert events == [("post_init", 3)]

    original.count = -1
    with pytest.raises(ValueError, match="negative count"):
        original.copy()


def test_config_base_does_not_add_fields_or_serialized_keys():
    expected_keys = {"count", "values", "mapping", "nested"}

    assert {field.name for field in fields(CopyCfg)} == expected_keys
    assert class_to_dict(CopyCfg()) == {
        "count": 1,
        "values": [1, 2],
        "mapping": {"left": [3]},
        "nested": {"labels": ["original"]},
    }


def test_class_to_dict_preserves_nested_tensors():
    tensor = torch.tensor([1.0, 2.0])

    result = class_to_dict({"direct": tensor, "nested": [{"tensor": tensor}]})

    assert result["direct"] is tensor
    assert result["nested"][0]["tensor"] is tensor


def test_class_to_dict_rejects_top_level_tensor():
    with pytest.raises(ValueError, match="Converting Tensor could not produce a dictionary."):
        class_to_dict(torch.tensor([1.0]))


def test_decorator_preserves_an_explicit_copy_override():
    @configclass
    class OverrideCfg(CopyCfg):
        def copy(self) -> Self:
            copied = super().copy()
            copied.count += 1
            return copied

    original = OverrideCfg(count=3)

    copied = original.copy()

    assert_type(copied, OverrideCfg)
    assert copied.count == 4
    assert original.count == 3


def test_legacy_decorator_only_config_uses_the_shared_copy_implementation():
    @configclass
    class LegacyCfg:
        values: list[int] = [1]

    original = LegacyCfg()
    # Inspect the injected method explicitly: legacy classes intentionally have
    # no static declaration of copy, but retain the runtime API.
    copy_method = vars(LegacyCfg)["copy"]
    assert copy_method is ConfigBase.copy
    copied = copy_method(original)

    assert type(copied) is LegacyCfg
    assert copied is not original
    assert copied == original
    copied.values.append(2)
    assert original.values == [1]


def test_config_base_copy_rejects_a_non_dataclass():
    with pytest.raises(TypeError, match=r"ConfigBase.copy\(\) requires a dataclass instance"):
        ConfigBase().copy()


def test_asset_config_copy_preserves_its_type_and_nested_config_isolation():
    copied = FRANKA_PANDA_CFG.copy()

    assert_type(copied, ArticulationCfg)
    assert_type(copied.copy().ee_frame_name, str | None)
    assert type(copied) is ArticulationCfg
    assert copied is not FRANKA_PANDA_CFG
    assert copied.plx_cfg is not FRANKA_PANDA_CFG.plx_cfg
    assert copied.plx_cfg.model_name == FRANKA_PANDA_CFG.plx_cfg.model_name
