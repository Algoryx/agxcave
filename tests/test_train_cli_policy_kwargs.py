import pytest
import torch

from agxcave.cli.train_impl import _parse_policy_kwargs


def test_parse_policy_kwargs_rejects_null_config():
    with pytest.raises(ValueError, match="cannot be null"):
        _parse_policy_kwargs(None)


# The `sb3_ppo_cfg.yaml` has an optional mapping key called `policy_kwargs`.
# It should allow common torch functions that are whitelisted.
def test_parse_policy_kwargs_resolves_torch_nn_symbols_in_yaml_mapping():
    policy_kwargs = _parse_policy_kwargs({"activation_fn": "nn.ELU", "net_arch": [512, 256, 128]})

    assert policy_kwargs == {"activation_fn": torch.nn.ELU, "net_arch": [512, 256, 128]}


# This is the legacy way to specify `policy_kwargs` that we no longer want to support.
def test_parse_policy_kwargs_rejects_legacy_string_config():
    with pytest.raises(TypeError, match="YAML mapping"):
        _parse_policy_kwargs("dict(activation_fn=nn.ELU, net_arch=[512, 256, 128])")


# Should not allow custom functions. If you want to add more functions they have to be whitelisted.
def test_parse_policy_kwargs_rejects_unknown_torch_nn_symbol():
    with pytest.raises(ValueError, match="Unknown torch.nn symbol"):
        _parse_policy_kwargs({"activation_fn": "nn.DoesNotExist"})
