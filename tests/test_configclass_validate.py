import pytest

pytest.importorskip("agx")

from agxcave.agxenvs.utils.configclass import ConfigBase, MISSING, configclass


@configclass
class _CustomValidateCfg(ConfigBase):
    count: int = MISSING
    validate_calls: list = []

    def validate(self):
        self.validate_calls.append("custom")
        assert self.count >= 1, "count must be >=1"


def test_configclass_validate_runs_generic_missing_check_before_custom_validate():
    cfg = _CustomValidateCfg()

    with pytest.raises(TypeError, match="count"):
        cfg.validate()

    # the generic MISSING check must short-circuit before the custom validate runs,
    # otherwise a MISSING field would trip a confusing error in a user assertion
    assert cfg.validate_calls == []


def test_configclass_validate_runs_custom_validate_when_no_fields_missing():
    cfg = _CustomValidateCfg(count=0)

    with pytest.raises(AssertionError, match="count must be >=1"):
        cfg.validate()

    assert cfg.validate_calls == ["custom"]


def test_configclass_validate_succeeds_when_generic_and_custom_checks_pass():
    cfg = _CustomValidateCfg(count=5)

    cfg.validate()

    assert cfg.validate_calls == ["custom"]


def test_generic_validation_is_inherited_and_reports_nested_missing_fields():
    @configclass
    class NestedCfg(ConfigBase):
        count: int = MISSING

    @configclass
    class RootCfg(ConfigBase):
        nested: list[NestedCfg] = [NestedCfg()]

    @configclass
    class ChildCfg(RootCfg):
        label: str = "child"

    assert RootCfg.validate is ConfigBase.validate
    assert ChildCfg.validate is ConfigBase.validate
    cfg = ChildCfg()

    with pytest.raises(TypeError, match=r"nested\[0\]\.count"):
        cfg.validate()

    cfg.nested[0].count = 1
    assert cfg.validate() == []


def test_inherited_custom_validation_runs_once_and_only_after_missing_check():
    @configclass
    class ChildCfg(_CustomValidateCfg):
        label: str = "child"

    cfg = ChildCfg()
    with pytest.raises(TypeError, match="count"):
        cfg.validate()
    assert cfg.validate_calls == []

    cfg.count = 5
    assert cfg.validate() is None
    assert cfg.validate_calls == ["custom"]


def test_custom_validation_can_call_super():
    @configclass
    class ChildCfg(_CustomValidateCfg):
        def validate(self) -> None:
            super().validate()
            self.validate_calls.append("child")

    cfg = ChildCfg(count=5)

    assert cfg.validate() is None
    assert cfg.validate_calls == ["custom", "child"]


def test_legacy_custom_validation_keeps_the_required_field_check():
    @configclass
    class LegacyCfg:
        count: int = MISSING
        calls: list[str] = []

        def validate(self) -> None:
            self.calls.append("custom")

    cfg = LegacyCfg()
    with pytest.raises(TypeError, match="count"):
        cfg.validate()
    assert cfg.calls == []

    cfg.count = 5
    assert cfg.validate() is None
    assert cfg.calls == ["custom"]
