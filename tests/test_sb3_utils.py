import importlib.util
from pathlib import Path

import pytest


@pytest.fixture()
def sb3_utils_module():
    module_path = Path(__file__).resolve().parents[1] / "agxcave" / "agxrl" / "sb3" / "utils.py"
    spec = importlib.util.spec_from_file_location("_agxcave_test_sb3_utils", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_expected_vec_normalize_path_for_final_model(sb3_utils_module):
    model_path = "/tmp/run/final_model.zip"

    assert sb3_utils_module.expected_vec_normalize_path(model_path) == "/tmp/run/vec_normalize.pkl"


def test_expected_vec_normalize_path_for_checkpoint(sb3_utils_module):
    model_path = "/tmp/run/model_checkpoint_1120000_steps.zip"

    assert sb3_utils_module.expected_vec_normalize_path(model_path) == "/tmp/run/vec_normalize_1120000_steps.pkl"


@pytest.mark.parametrize(
    ("agent_cfg", "expected"),
    [
        ({"normalize_obs": True}, True),
        ({"normalize_obs": False}, False),
    ],
)
def test_normalize_obs_enabled_reads_required_config_key(sb3_utils_module, agent_cfg, expected):
    assert sb3_utils_module.normalize_obs_enabled(agent_cfg) is expected


@pytest.mark.parametrize("agent_cfg", [None, {}])
def test_normalize_obs_enabled_requires_explicit_config_key(sb3_utils_module, agent_cfg):
    with pytest.raises(KeyError, match="normalize_obs"):
        sb3_utils_module.normalize_obs_enabled(agent_cfg)
