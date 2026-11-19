from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import pytest
from gymnasium.envs.registration import EnvSpec
from hydra.core.config_store import ConfigStore

try:
    from agxcave.agxenvs.assets import MeshRigidBodyCfg
    from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactReductionMode, ParamDirection
    from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
    from agxcave.agxenvs.utils.hydra_utils import hydra_task_config
except Exception:
    pytest.skip("AGX Dynamics bindings are required to test Hydra enum rehydration.", allow_module_level=True)


@configclass
class _HydraEnumOverrideEnvCfg(ConfigBase):
    """Test-only task configuration with two distinct enum types."""

    param_direction: tuple[float, ParamDirection] = (0.4, ParamDirection.PRIMARY_DIRECTION)
    contact_reduction_mode: tuple[float, ContactReductionMode] = (0.0, ContactReductionMode.REDUCE_NONE)


def test_hydra_override_rehydrates_the_reference_enum_type(monkeypatch, tmp_path):
    """Restore enum values from Hydra's serialized task configuration.

    Hydra serializes enum values in overrides. Before applying the resolved
    configuration, those values must be converted back to the enum types
    declared by their corresponding configuration fields.
    """
    task_name = "HydraEnumOverrideTest-v0"
    monkeypatch.setitem(
        gym.registry,
        task_name,
        EnvSpec(
            id=task_name,
            entry_point="agxcave.agxenvs:ManagerBasedEnv",
            kwargs={"env_cfg_entry_point": f"{__name__}:_HydraEnumOverrideEnvCfg"},
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            "env.contact_reduction_mode=[0.0,{_name_:REDUCE_ALL,_value_:2,_sort_order_:2}]",
            f"hydra.run.dir={tmp_path}",
            "hydra.output_subdir=null",
            "hydra.job.chdir=false",
        ],
    )
    monkeypatch.delitem(ConfigStore.instance().repo, f"{task_name}.yaml", raising=False)
    resolved_configs = []

    @hydra_task_config(task_name, "")
    def run(env_cfg, _agent_cfg):
        resolved_configs.append(env_cfg)

    try:
        run()
    finally:
        ConfigStore.instance().repo.pop(f"{task_name}.yaml", None)

    assert len(resolved_configs) == 1
    assert resolved_configs[0].contact_reduction_mode == (0.0, ContactReductionMode.REDUCE_ALL)


@configclass
class _MeshSceneCfg(ConfigBase):
    stone: MeshRigidBodyCfg = MeshRigidBodyCfg(mesh_file=Path("collision.obj"))


@configclass
class _MeshEnvCfg(ConfigBase):
    scene: _MeshSceneCfg = _MeshSceneCfg()


def test_hydra_overrides_mesh_paths_including_unset_visual(monkeypatch, tmp_path):
    task_name = "HydraMeshOverrideTest-v0"
    monkeypatch.setitem(
        gym.registry,
        task_name,
        EnvSpec(
            id=task_name,
            entry_point="agxcave.agxenvs:ManagerBasedEnv",
            kwargs={"env_cfg_entry_point": f"{__name__}:_MeshEnvCfg"},
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            "env.scene.stone.mesh_file=other.obj",
            "env.scene.stone.visual_mesh_file=visual.obj",
            f"hydra.run.dir={tmp_path}",
            "hydra.output_subdir=null",
            "hydra.job.chdir=false",
        ],
    )
    resolved_configs = []

    @hydra_task_config(task_name, "")
    def run(env_cfg, _agent_cfg):
        resolved_configs.append(env_cfg)

    try:
        run()
    finally:
        ConfigStore.instance().repo.pop(f"{task_name}.yaml", None)

    assert len(resolved_configs) == 1
    assert resolved_configs[0].scene.stone.mesh_file == Path("other.obj")
    assert resolved_configs[0].scene.stone.visual_mesh_file == Path("visual.obj")
