import importlib.util
from pathlib import Path

import pytest


@pytest.fixture()
def sb3_utils_module():
    module_path = Path(__file__).resolve().parents[1] / "agxcave" / "agxrl" / "sb3" / "utils.py"
    spec = importlib.util.spec_from_file_location("_agxcave_test_sb3_utils", module_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_expected_vec_normalize_path_for_final_model(sb3_utils_module, tmp_path):
    model_path = tmp_path / "final_model.zip"

    assert sb3_utils_module.expected_vec_normalize_path(str(model_path)) == str(tmp_path / "vec_normalize.pkl")


def test_expected_vec_normalize_path_for_checkpoint(sb3_utils_module, tmp_path):
    model_path = tmp_path / "model_checkpoint_1120000_steps.zip"

    assert sb3_utils_module.expected_vec_normalize_path(str(model_path)) == str(
        tmp_path / "vec_normalize_1120000_steps.pkl"
    )


@pytest.mark.parametrize(
    ("agent_cfg", "expected"),
    [
        ({"normalize_obs": True}, True),
        ({"normalize_obs": False}, False),
    ],
)
def test_normalize_obs_enabled_reads_config_key(sb3_utils_module, agent_cfg, expected):
    assert sb3_utils_module.normalize_obs_enabled(agent_cfg) is expected


@pytest.mark.parametrize("agent_cfg", [None, {}])
def test_normalize_obs_enabled_defaults_to_false_when_omitted(sb3_utils_module, agent_cfg):
    assert sb3_utils_module.normalize_obs_enabled(agent_cfg) is False
