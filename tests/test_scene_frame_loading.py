"""Explicit legacy scene migration through saved-YAML and Hydra consumers."""

import sys

import gymnasium as gym
from gymnasium.envs.registration import EnvSpec
from hydra.core.config_store import ConfigStore
import pytest
import yaml

from agxcave.agxenvs.scene import FrameCfg, InteractiveSceneCfg
from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
from agxcave.cli.play.play_sb3_impl import _load_play_env_cfg


@configclass
class _FrameSceneCfg(InteractiveSceneCfg):
    target: FrameCfg = FrameCfg()


@configclass
class _FrameEnvCfg(ConfigBase):
    scene: _FrameSceneCfg = _FrameSceneCfg()


@pytest.mark.parametrize("position", [None, [0.2, 4.0, 2.0]])
def test_explicit_scene_yaml_migration_through_saved_play_loader(tmp_path, position):
    saved = {"scene": {"target_position": position}}
    path = tmp_path / "env.yaml"
    path.write_text(yaml.safe_dump(saved), encoding="utf-8")
    model_path = str(tmp_path / "final_model.zip")
    cfg = _FrameEnvCfg() if position is not None else _EmptyEnvCfg()
    # Old keys are rejected, never silently discarded or kept as another goal source.
    with pytest.raises(KeyError, match="target_position"):
        _load_play_env_cfg(model_path, cfg, "Test-v0")
    legacy_position = saved["scene"].pop("target_position")
    if legacy_position is not None:
        saved["scene"]["target"] = {
            "class_type": "agxcave.agxenvs.scene.frame:Frame",
            "pos": legacy_position,
            "rot": [0.0, 0.0, 1.0, 0.0],
            "debug_vis": True,
        }
    path.write_text(yaml.safe_dump(saved), encoding="utf-8")
    _load_play_env_cfg(model_path, cfg, "Test-v0")
    assert "target_position" not in cfg.scene.to_dict()
    if isinstance(cfg, _FrameEnvCfg):
        assert cfg.scene.target.pos == (0.2, 4.0, 2.0)
        assert cfg.scene.target.rot == (0.0, 0.0, 1.0, 0.0)
        assert cfg.scene.target.debug_vis


@configclass
class _EmptyEnvCfg(ConfigBase):
    scene: InteractiveSceneCfg = InteractiveSceneCfg()


def test_migrated_scene_yaml_and_pose_override_through_hydra(monkeypatch, tmp_path):
    task_name = "HydraFrameMigrationTest-v0"
    monkeypatch.setitem(
        gym.registry,
        task_name,
        EnvSpec(
            id=task_name,
            entry_point="agxcave.agxenvs:ManagerBasedEnv",
            kwargs={"env_cfg_entry_point": f"{__name__}:_FrameEnvCfg"},
        ),
    )
    # Equivalent to replacing legacy scene.target_position in an external config.
    config = {
        "defaults": [task_name, "_self_"],
        "env": {"scene": {"target": {"pos": [0.2, 4.0, 2.0], "debug_vis": True}}},
    }
    (tmp_path / "migrated.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            "--config-path",
            str(tmp_path),
            "--config-name",
            "migrated",
            "env.scene.target.pos=[1.0,2.0,3.0]",
            f"hydra.run.dir={tmp_path / 'run'}",
            "hydra.output_subdir=null",
            "hydra.job.chdir=false",
        ],
    )
    monkeypatch.delitem(ConfigStore.instance().repo, f"{task_name}.yaml", raising=False)
    resolved = []

    @hydra_task_config(task_name, "")
    def run(env_cfg, _agent_cfg):
        resolved.append(env_cfg)

    try:
        run()
    finally:
        ConfigStore.instance().repo.pop(f"{task_name}.yaml", None)
    assert len(resolved) == 1
    assert isinstance(resolved[0].scene.target, FrameCfg)
    assert resolved[0].scene.target.pos == (1.0, 2.0, 3.0)
    assert resolved[0].scene.target.debug_vis
