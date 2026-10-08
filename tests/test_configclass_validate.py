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
