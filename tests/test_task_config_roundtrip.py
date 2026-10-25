import sys
from typing import cast

import pytest
import yaml

pytest.importorskip("agx")

import agx

from hydra.core.config_store import ConfigStore

from agxcave.agxenvs import ManagerBasedEnvCfg
from agxcave.agxenvs.scene.materials.contact_material_cfg import FrictionModelCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import LoadOrGenerateAndSetSlopeCfg
from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.agxenvs.utils.parse_cfg import load_cfg_from_registry
from agxcave.agxtasks import get_registered_task_ids
from agxcave.agxtasks.WARA.config.lift_part_easy_cfg import LiftPartPolicyEnv


def test_default_friction_model_roundtrip():
    cfg = FrictionModelCfg()
    saved = cfg.to_dict()

    cfg.from_dict(saved)

    assert cfg.to_dict() == saved
    assert cfg.solve == agx.FrictionModel.DIRECT
    assert type(cfg.solve) is int


@pytest.mark.parametrize("slope", [8, 1])
def test_integer_valued_slope_roundtrip(slope):
    cfg = LoadOrGenerateAndSetSlopeCfg(slope_deg=slope)
    saved = cfg.to_dict()

    cfg.from_dict(saved)

    assert cfg.to_dict() == saved
    assert cfg.slope_deg == slope
    assert type(cfg.slope_deg) is int


def test_wara_skybox_roundtrip():
    env_cfg = cast(
        LiftPartPolicyEnv,
        load_cfg_from_registry("agxcave/Wara-Lift-Part-Easy-Policy-v0", "env_cfg_entry_point"),
    )
    cfg = env_cfg.scene.scene_decorator.sky_box
    assert cfg is not None
    saved = cfg.to_dict()

    cfg.from_dict(saved)

    assert cfg.to_dict() == saved
    assert cfg.size == 500
    assert type(cfg.size) is int


@pytest.mark.parametrize("task_id", sorted(get_registered_task_ids()))
def test_registered_task_config_roundtrip(task_id):
    cfg = cast(ManagerBasedEnvCfg, load_cfg_from_registry(task_id, "env_cfg_entry_point"))
    saved = cfg.to_dict()

    cfg.from_dict(saved)

    assert cfg.to_dict() == saved


@pytest.mark.parametrize("task_id", sorted(get_registered_task_ids()))
def test_registered_task_saved_yaml_roundtrip(task_id, tmp_path):
    pytest.importorskip("stable_baselines3")
    from agxcave.cli.play.play_sb3_cli import _load_play_env_cfg
    from agxcave.cli.train_cli import _cfg_to_yaml_data, _save_resolved_configs

    cfg = cast(ManagerBasedEnvCfg, load_cfg_from_registry(task_id, "env_cfg_entry_point"))
    saved = _cfg_to_yaml_data(cfg)
    _save_resolved_configs(str(tmp_path), cfg, {})

    restored = _load_play_env_cfg(str(tmp_path / "model.zip"), cfg.copy(), task_id)

    # Serialized comparison also handles NaN defaults in height scanners.
    assert yaml.safe_dump(_cfg_to_yaml_data(restored)) == yaml.safe_dump(saved)


@pytest.mark.parametrize(
    "task_id",
    ["agxcave/Lift-Cube-Franka-v0", "agxcave/Trenching-v0", "agxcave/Wara-Lift-Part-Easy-Policy-v0"],
)
def test_hydra_resolves_registered_task_defaults_without_simulation(task_id, monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            f"hydra.run.dir={tmp_path}",
            "hydra.output_subdir=null",
            "hydra.job.chdir=false",
        ],
    )
    # Restore the task group while preserving Hydra's lazily registered plugins.
    store = ConfigStore.instance()
    namespace, _, _ = task_id.rpartition("/")
    monkeypatch.setitem(store.repo, namespace, store.repo.get(namespace, {}).copy())
    reached_callback = []

    @hydra_task_config(task_id, "sb3_cfg_entry_point")
    def run(env_cfg: ManagerBasedEnvCfg, agent_cfg):
        assert isinstance(env_cfg, ManagerBasedEnvCfg)
        assert agent_cfg is not None
        reached_callback.append(task_id)

    run()

    assert reached_callback == [task_id]
