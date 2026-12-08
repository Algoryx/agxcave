from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import pytest
from gymnasium.envs.registration import EnvSpec
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

try:
    from agxcave.agxenvs.assets import MeshRigidBodyCfg
    from agxcave.agxenvs.scene.materials.contact_material_cfg import ContactReductionMode, ParamDirection
    from agxcave.agxenvs.terrains.terrain_model import ParticleMaterialMode, ParticleUpsamplingMode
    from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg
    from agxcave.agxenvs.utils.configclass import ConfigBase, configclass
    from agxcave.agxenvs.utils.hydra_utils import _rehydrate_enum_values, hydra_task_config
except Exception:
    pytest.skip("AGX Dynamics bindings are required to test Hydra enum rehydration.", allow_module_level=True)


@configclass
class _HydraEnumOverrideEnvCfg(ConfigBase):
    """Test-only task configuration with contact and terrain enums."""

    terrain: DeformableTerrainCfg = DeformableTerrainCfg()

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


@pytest.mark.parametrize(
    ("material", "upsampling"),
    [
        (ParticleMaterialMode.INHERIT_TERRAIN, ParticleUpsamplingMode.DISABLED),
        (ParticleMaterialMode.INHERIT_TERRAIN, ParticleUpsamplingMode.PARTICLE_BOUND),
        (ParticleMaterialMode.DEFAULT, ParticleUpsamplingMode.VOXEL_GRID),
    ],
)
def test_hydra_terrain_particle_enum_overrides_and_yaml_roundtrip(monkeypatch, tmp_path, material, upsampling):
    task_name = "HydraTerrainParticleEnumTest-v0"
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
            f"env.terrain.particle_material_mode={material.name}",
            f"env.terrain.particle_upsampling_mode={upsampling.name}",
            "env.terrain.particle_upsampling_factor=8",
            f"hydra.run.dir={tmp_path}",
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

    terrain = resolved[0].terrain
    assert terrain.particle_material_mode is material
    assert terrain.particle_upsampling_mode is upsampling
    assert terrain.particle_upsampling_factor == 8
    saved = OmegaConf.to_yaml(OmegaConf.create(terrain.to_dict()))
    loaded = OmegaConf.to_container(OmegaConf.create(saved), resolve=True)
    restored = DeformableTerrainCfg()
    restored.from_dict(_rehydrate_enum_values(loaded, restored))
    assert restored.particle_material_mode is material
    assert restored.particle_upsampling_mode is upsampling
    assert restored.particle_upsampling_factor == 8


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
