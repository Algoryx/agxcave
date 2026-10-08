from typing import Any, Self, assert_type

import pytest

pytest.importorskip("agx")

from agxcave.agxenvs.utils.configclass import ConfigBase, configclass


@configclass
class NestedCfg(ConfigBase):
    labels: list[str] = ["original"]


@configclass
class HelperCfg(ConfigBase):
    count: int = 1
    values: list[int] = [2]
    nested: NestedCfg = NestedCfg()


@configclass
class ChildCfg(HelperCfg):
    label: str = "child"


def test_config_helpers_are_inherited_and_have_typed_results():
    cfg = ChildCfg()

    assert ChildCfg.to_dict is ConfigBase.to_dict
    assert ChildCfg.from_dict is ConfigBase.from_dict
    assert ChildCfg.replace is ConfigBase.replace
    assert ChildCfg.validate is ConfigBase.validate
    assert_type(cfg.to_dict(), dict[str, Any])
    assert_type(cfg.from_dict({"count": 3}), None)
    assert_type(cfg.validate(), list[str] | None)
    assert cfg.to_dict() == {
        "count": 3,
        "values": [2],
        "nested": {"labels": ["original"]},
        "label": "child",
    }
    assert cfg.validate() == []


def test_replace_preserves_type_and_isolates_mutable_members():
    original = ChildCfg()

    replaced = original.replace(count=5, label="replaced")

    assert_type(HelperCfg().replace(count=3), HelperCfg)
    assert_type(replaced, ChildCfg)
    assert_type(replaced.replace().label, str)
    assert type(replaced) is ChildCfg
    assert replaced is not original
    assert replaced.count == 5
    assert replaced.label == "replaced"
    replaced.values.append(3)
    replaced.nested.labels.append("replaced")
    assert original.count == 1
    assert original.label == "child"
    assert original.values == [2]
    assert original.nested.labels == ["original"]


def test_replace_rejects_unknown_fields_and_non_dataclasses():
    with pytest.raises(TypeError, match="unknown_field"):
        HelperCfg().replace(unknown_field=3)

    with pytest.raises(TypeError, match=r"ConfigBase.replace\(\) requires a dataclass instance"):
        ConfigBase().replace()


def test_replace_runs_post_init_without_running_validation():
    events: list[tuple[str, int]] = []

    @configclass
    class HookCfg(ConfigBase):
        count: int = 1

        def __post_init__(self):
            events.append(("post_init", self.count))

        def validate(self) -> None:
            events.append(("validate", self.count))

    original = HookCfg()
    events.clear()

    replaced = original.replace(count=5)

    assert replaced.count == 5
    assert events == [("post_init", 5)]


def test_decorator_preserves_helper_overrides():
    @configclass
    class OverrideCfg(HelperCfg):
        def to_dict(self) -> dict[str, Any]:
            return {"custom_count": self.count}

        def from_dict(self, data: dict[str, Any]) -> None:
            self.count = data["custom_count"]

        def replace(self, **kwargs: Any) -> Self:
            replaced = super().replace(**kwargs)
            replaced.count += 1
            return replaced

    cfg = OverrideCfg()

    cfg.from_dict({"custom_count": 3})

    assert cfg.to_dict() == {"custom_count": 3}
    assert cfg.replace().count == 4
    assert_type(cfg.replace(), OverrideCfg)
    assert cfg.count == 3


def test_legacy_config_receives_all_shared_helpers():
    @configclass
    class LegacyCfg:
        count: int = 1
        values: list[int] = [2]

    cfg = LegacyCfg()
    # Legacy methods are intentionally supplied dynamically. Inspect them here
    # without requiring a static declaration on the compatibility fixture.
    methods = vars(LegacyCfg)
    assert methods["to_dict"] is ConfigBase.to_dict
    assert methods["from_dict"] is ConfigBase.from_dict
    assert methods["replace"] is ConfigBase.replace
    assert methods["copy"] is ConfigBase.copy
    assert methods["validate"] is ConfigBase.validate

    assert methods["from_dict"](cfg, {"count": 3}) is None
    assert methods["to_dict"](cfg) == {"count": 3, "values": [2]}
    assert methods["validate"](cfg) == []
    replaced = methods["replace"](cfg, count=5)
    assert type(replaced) is LegacyCfg
    assert replaced.count == 5
    replaced.values.append(4)
    assert cfg.count == 3
    assert cfg.values == [2]
