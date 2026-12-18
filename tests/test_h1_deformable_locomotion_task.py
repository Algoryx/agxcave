"""Separate task identities, shared policy contract and documented playback settings."""

from dataclasses import fields
from pathlib import Path
import shlex
from typing import cast

import agx
import agxSDK
import agxTerrain
import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.assets import Articulation
from agxcave.agxenvs.assets.unitree_h1.unitree_h1 import UNITREE_H1_CFG, UNITREE_H1_DEFORMABLE_CFG
from agxcave.agxenvs.managers.curriculum_manager import CurriculumManager
from agxcave.agxenvs.scene.materials.contact_material_cfg import FrictionModelCfg
from agxcave.agxenvs.terrains import HeightfieldGeneratorCfg
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import AndFlatInCenterCfg, CombinedHeightfieldRecipeCfg
from agxcave.agxenvs.terrains.terrain_model_cfg import DeformableTerrainCfg, RigidTerrainCfg
from agxcave.agxenvs.utils.cleanup import CleanupStack
from agxcave.agxenvs.utils.hydra_utils import register_task_to_hydra
from agxcave.agxtasks.locomotion.config.unitree_h1.base_locomotion_cfg import H1LocomotionEnvCfg, H1SceneCfg
from agxcave.agxtasks.locomotion.config.unitree_h1.deformable_locomotion_cfg import DeformableLocomotionEnvCfg
from agxcave.agxtasks.locomotion.config.unitree_h1.locomotion_cfg import LocomotionEnvCfg
from agxcave.agxtasks.locomotion.mdp.curriculums import WalkingCurriculum
from agxcave.cli.play.play_sb3_impl import _apply_play_hydra_overrides, _load_play_env_cfg
from agxcave.cli.train_impl import _save_resolved_configs

ROOT = Path(__file__).resolve().parents[1]
RIGID_TASK = "agxcave/UnitreeH1-Locomotion-v0"
SOIL_TASK = "agxcave/UnitreeH1-Locomotion-DeformableTerrain-v0"
MODEL = ROOT / "pretrained/agxcave/UnitreeH1-Locomotion-v0/sb3/final_model.zip"
SOIL_MODEL_DIR = ROOT / "pretrained" / SOIL_TASK / "sb3"
SAND_TRAINED_MODEL = SOIL_MODEL_DIR / "sand_trained.zip"
SOLID_TRAINED_MODEL = SOIL_MODEL_DIR / "solid_trained.zip"


def _keyboard_command_from_guide() -> list[str]:
    guide = (ROOT / "docs/tasks/unitree_h1_locomotion_deformable_terrain.md").read_text()
    command = next(block for block in guide.split("```bash\n")[1:] if "--command-device keyboard" in block)
    tokens = shlex.split(command.split("```", 1)[0].replace("\\\n", " "))
    return tokens


def test_tasks_register_distinct_scenes_with_shared_manual_controls() -> None:
    rigid, _ = register_task_to_hydra(RIGID_TASK, "sb3_ppo_cfg_entry_point")
    soil, _ = register_task_to_hydra(SOIL_TASK, "sb3_ppo_cfg_entry_point")
    assert isinstance(rigid, LocomotionEnvCfg)
    assert isinstance(soil, DeformableLocomotionEnvCfg)
    assert isinstance(rigid, H1LocomotionEnvCfg)
    assert isinstance(soil, H1LocomotionEnvCfg)
    assert not isinstance(soil, LocomotionEnvCfg)
    for cfg in (rigid, soil):
        assert isinstance(cfg.scene, H1SceneCfg)
        order = [field.name for field in fields(cfg.scene)]
        assert order.index("terrain") < order.index("robot")
        robot = cfg.scene.robot
        origin_name = robot.plx_cfg.get_full_name(robot.reference_body_name)
        assert cfg.scene.viewer is not None and cfg.scene.viewer.origin_name == origin_name
        assert cfg.scene.terrain_height_scanner.anchor.source_type == "body"
        assert cfg.scene.terrain_height_scanner.anchor.source_name == origin_name
        assert cfg.scene.terrain_height_scanner.height_field_geometry_name == cfg.scene.terrain.name
        assert cfg.scene.contact_sensor.model_name == robot.plx_cfg.get_full_model_name()
    assert isinstance(rigid.scene.terrain, RigidTerrainCfg)
    assert isinstance(soil.scene.terrain, DeformableTerrainCfg)
    assert rigid.scene.robot.class_type is Articulation
    assert soil.scene.robot.class_type is Articulation
    assert soil.scene.robot.plx_cfg.model_name == UNITREE_H1_DEFORMABLE_CFG.plx_cfg.model_name
    assert rigid.scene.robot.plx_cfg.model_name == UNITREE_H1_CFG.plx_cfg.model_name
    assert rigid.scene.terrain_height_scanner.height_read_mode == "snapshot"
    assert rigid.scene.terrain_height_scanner.update_terrain_heights_every == "reset"
    assert soil.scene.terrain_height_scanner.height_read_mode == "live"
    assert soil.scene.terrain_height_scanner.update_terrain_heights_every == "step"
    assert soil.scene.terrain_height_scanner.update_period == 0.0
    assert rigid.commands.base_velocity.curriculum
    assert not soil.commands.base_velocity.curriculum
    assert (
        gym.spec(RIGID_TASK).kwargs["command_play_cfg_entry_point"]
        == gym.spec(SOIL_TASK).kwargs["command_play_cfg_entry_point"]
    )


def test_shared_h1_base_requires_a_concrete_scene_selection() -> None:
    cfg = H1LocomotionEnvCfg()
    with pytest.raises(TypeError) as error:
        cfg.validate()
    assert "scene" in str(error.value)
    with pytest.raises(TypeError) as error:
        H1SceneCfg().validate()
    assert "terrain" in str(error.value)
    assert "robot" in str(error.value)
    assert "viewer.origin_name" in str(error.value)
    assert "terrain_height_scanner.anchor.source_name" in str(error.value)
    assert "terrain_height_scanner.height_field_geometry_name" in str(error.value)
    assert "contact_sensor.model_name" in str(error.value)


def test_shared_policy_definitions_and_config_instances_are_isolated() -> None:
    rigid = LocomotionEnvCfg()
    soil = DeformableLocomotionEnvCfg()
    another_soil = DeformableLocomotionEnvCfg()
    before = rigid.to_dict()
    another_before = another_soil.to_dict()
    soil.play_mode()
    for section in ("actions", "observations", "rewards", "terminations"):
        assert soil.to_dict()[section] == before[section]
    soil.rewards.tracking_lin_vel_x.weight = 99.0
    soil.commands.base_velocity.ranges.lin_vel_x = (-0.1, 0.1)
    soil.scene.terrain.initial_compaction = 0.9
    assert soil.scene.viewer is not None
    soil.scene.viewer.camera_mode = "free"
    assert rigid.to_dict() == before
    assert another_soil.to_dict() == another_before


@pytest.mark.parametrize("bundled", [False, True], ids=["saved-overrides", "bundled-reference"])
def test_documented_playback_profile_follows_saved_training_config(tmp_path: Path, bundled: bool) -> None:
    checkpoint = SAND_TRAINED_MODEL
    if not bundled:
        saved = DeformableLocomotionEnvCfg()
        # Saved training conditions differ from the task-owned playback profile.
        saved.commands.base_velocity.curriculum = True
        saved.commands.base_velocity.ranges.lin_vel_x = (-0.5, 0.5)
        saved.curriculums.vel_prog.params["initial_cycle_time"] = 0.64
        saved.commands.base_velocity.ranges.lin_vel_y = (-0.1, 0.1)
        saved.commands.base_velocity.ranges.ang_vel_z = (-0.2, 0.2)
        terrain = saved.scene.terrain
        terrain.num_elements_x = terrain.num_elements_y = 251
        terrain.soil_particle_size_scaling = 1.0
        terrain.terrain_material = "dirt_1"
        terrain.initial_compaction = 0.9
        terrain.initial_compaction_depth = 0.08
        terrain.max_depth = 2.0
        terrain.regenerate_each_episode = False
        terrain.render_compaction = False
        assert isinstance(terrain.heightfield, HeightfieldGeneratorCfg)
        assert isinstance(terrain.heightfield.recipe, CombinedHeightfieldRecipeCfg)
        patch = terrain.heightfield.recipe.children[-1]
        assert isinstance(patch, AndFlatInCenterCfg)
        patch.enabled = False
        assert saved.scene.viewer is not None
        saved.scene.viewer.camera_mode = "free"
        saved.terminations.max_steps.params["limit"] = 50
        _save_resolved_configs(str(tmp_path), saved, {})
        checkpoint = tmp_path / "model.zip"
    cfg = _load_play_env_cfg(str(checkpoint), DeformableLocomotionEnvCfg(), SOIL_TASK)
    assert "--hydra-override" not in _keyboard_command_from_guide()
    cfg.play_mode()
    cfg = cast(DeformableLocomotionEnvCfg, cfg)
    t = cfg.scene.terrain
    assert (t.num_elements_x, t.num_elements_y, t.element_size, t.soil_particle_size_scaling) == (801, 801, 0.02, 0.5)
    assert (t.terrain_material, t.initial_compaction, t.initial_compaction_depth, t.max_depth) == (
        "sand_1",
        0.85,
        0.10,
        1.0,
    )
    assert t.regenerate_each_episode and t.render_compaction
    assert isinstance(t.heightfield, HeightfieldGeneratorCfg)
    assert isinstance(t.heightfield.recipe, CombinedHeightfieldRecipeCfg)
    patch = t.heightfield.recipe.children[-1]
    assert isinstance(patch, AndFlatInCenterCfg) and patch.enabled
    assert (patch.width, patch.transition_width, patch.pitch_deg, patch.randomize_orientation) == (0.8, 0.25, 0, False)
    assert cfg.terminations.max_steps.params["limit"] == 2000
    assert not cfg.commands.base_velocity.curriculum
    assert cfg.commands.base_velocity.ranges.lin_vel_x == (-1.0, 2.0)
    assert cfg.commands.base_velocity.ranges.lin_vel_y == (-0.5, 0.5)
    assert cfg.commands.base_velocity.ranges.ang_vel_z == (-1.0, 1.0)
    assert cfg.curriculums.vel_prog.params["initial_cycle_time"] == 0.54872
    assert cfg.curriculums.terrain_prog.params["enabled"] is False
    assert cfg.curriculums.terrain_prog.params["initial_difficulty"] == 5.0
    assert cfg.curriculums.terrain_prog.params["max_difficulty"] == 5.0
    assert cfg.scene.viewer is not None and cfg.scene.viewer.camera_mode == "orbit"
    before = cfg.to_dict()
    cfg.play_mode()
    assert cfg.to_dict() == before


def test_explicit_overrides_can_customize_deformable_playback_profile() -> None:
    cfg = DeformableLocomotionEnvCfg()
    cfg.scene.viewer = None
    cfg.play_mode()
    cfg, _ = _apply_play_hydra_overrides(
        cfg,
        {},
        [
            "++env.scene.terrain.num_elements_x=251",
            "env.scene.terrain.soil_particle_size_scaling=1.0",
            "env.curriculums.terrain_prog.params.initial_difficulty=2.5",
            "env.curriculums.terrain_prog.params.max_difficulty=2.5",
            "++env.curriculums.vel_prog.params.initial_cycle_time=0.6",
            "env.scene.terrain.heightfield.recipe.children.2.enabled=false",
            "env.scene.terrain.heightfield.recipe.children.2.width=0.6",
        ],
    )
    assert cfg.scene.terrain.num_elements_x == 251
    assert cfg.scene.terrain.soil_particle_size_scaling == 1.0
    assert cfg.curriculums.terrain_prog.params["initial_difficulty"] == 2.5
    assert cfg.curriculums.terrain_prog.params["max_difficulty"] == 2.5
    assert cfg.curriculums.vel_prog.params["initial_cycle_time"] == 0.6
    assert isinstance(cfg.scene.terrain.heightfield, HeightfieldGeneratorCfg)
    assert isinstance(cfg.scene.terrain.heightfield.recipe, CombinedHeightfieldRecipeCfg)
    patch = cfg.scene.terrain.heightfield.recipe.children[2]
    assert isinstance(patch, AndFlatInCenterCfg)
    assert not patch.enabled and patch.width == 0.6
    assert patch.transition_width == 0.25
    assert cfg.scene.viewer is None


def test_rigid_playback_uses_scale_box_when_saved_friction_model_is_unset(tmp_path: Path) -> None:
    saved = LocomotionEnvCfg()
    saved.scene.foot_ground_cm.friction_model = None
    _save_resolved_configs(str(tmp_path), saved, {})

    cfg = _load_play_env_cfg(str(tmp_path / "model.zip"), LocomotionEnvCfg(), RIGID_TASK)
    cfg.play_mode()
    assert cfg.scene.foot_ground_cm.friction_model == FrictionModelCfg()


@pytest.mark.parametrize("deformable", [False, True], ids=["rigid", "deformable"])
def test_bundled_policy_predicts_for_both_native_task_contracts(deformable: bool) -> None:
    cfg = DeformableLocomotionEnvCfg() if deformable else LocomotionEnvCfg()
    cfg.seed = 123
    cfg.sim.headless = True
    cfg.sim.render_interval = 0
    cfg.scene.robot.plx_cfg.visible = False
    cfg.scene.terrain.num_elements_x = cfg.scene.terrain.num_elements_y = 51
    cfg.scene.viewer = None
    with CleanupStack() as cleanup:
        env = ManagerBasedEnv(cfg)
        cleanup.callback(env.close)
        if not deformable:
            material = env.scene.contact_materials["foot_ground_cm"].contact_material
            friction_model = material.getFrictionModel()
            assert friction_model is not None
            assert friction_model.asScaleBoxFrictionModel() is not None
            assert friction_model.getSolveType() == agx.FrictionModel.DIRECT
        for checkpoint in (MODEL, SAND_TRAINED_MODEL, SOLID_TRAINED_MODEL):
            model = PPO.load(str(checkpoint), device="cpu")
            assert model.observation_space.shape == (75,)
            assert model.action_space.shape == (19,)
            assert env.action_space.shape == (19,)
            manager = cast(CurriculumManager, env.curriculum_manager)
            gait = cast(WalkingCurriculum, manager.get_term("vel_prog"))
            assert gait.cycle_time == (0.54872 if deformable else 0.64)
            for _ in range(2):
                observation, _ = env.reset()
                for _ in range(5):
                    policy = cast(dict[str, torch.Tensor], observation)["policy"].detach().cpu().numpy().reshape(75)
                    assert np.isfinite(policy).all()
                    action, _ = model.predict(policy, deterministic=True)
                    observation, reward, _, _, _ = env.step(action)
                    assert np.isfinite(reward)


def test_bundled_h1_playback_loads_openplx_feet_and_attachments() -> None:
    expected = UNITREE_H1_DEFORMABLE_CFG.plx_cfg
    cfg = _load_play_env_cfg(str(SAND_TRAINED_MODEL), DeformableLocomotionEnvCfg(), SOIL_TASK)
    scene = cfg.scene
    assert scene.robot.class_type is Articulation
    assert scene.robot.plx_cfg.model_name == expected.model_name
    assert scene.robot.plx_cfg.model_path == expected.model_path
    assert scene.terrain_height_scanner.anchor.source_name == expected.get_full_name("pelvis")
    assert scene.contact_sensor.model_name == expected.get_full_model_name()
    assert scene.viewer is not None
    assert scene.viewer.origin_name == expected.get_full_name("pelvis")
    assert isinstance(scene.terrain.heightfield, HeightfieldGeneratorCfg)
    assert isinstance(scene.terrain.heightfield.recipe, CombinedHeightfieldRecipeCfg)
    patch = scene.terrain.heightfield.recipe.children[2]
    assert isinstance(patch, AndFlatInCenterCfg)
    assert patch.enabled and patch.width == 0.8


def test_openplx_foot_deformers_displace_soil_after_each_reset() -> None:
    cfg = DeformableLocomotionEnvCfg()
    cfg.play_mode()
    cfg.seed = 1001
    cfg.sim.headless = True
    cfg.sim.render_interval = 0
    cfg.scene.terrain.num_elements_x = cfg.scene.terrain.num_elements_y = 201
    cfg.curriculums.terrain_prog.params.update(initial_difficulty=0.0, max_difficulty=0.0)
    model = PPO.load(str(SAND_TRAINED_MODEL), device="cpu")

    with CleanupStack() as cleanup:
        env = gym.make(SOIL_TASK, cfg=cfg)
        cleanup.callback(env.close)
        base = cast(ManagerBasedEnv, env.unwrapped)
        robot = base.scene.articulations["robot"]
        assert type(robot) is Articulation
        tools = agxSDK.TerrainToolInstanceRefVector()
        assert robot.assembly.collect(tools) == 2
        assert all(tool.getSimulation() == base.sim for tool in tools)

        terrain = agxTerrain.Terrain.findAll(base.sim)[0]
        base.command_manager.set_override("base_velocity", torch.tensor([0.55, 0.0, 0.0, 0.0]))
        for _ in range(2):
            obs, _ = env.reset(seed=1001)
            assert terrain.getNumSoilParticles() == 0
            for _ in range(50):
                observation = cast(dict[str, torch.Tensor], obs)["policy"].detach().cpu().numpy().reshape(75)
                action, _ = model.predict(observation, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(action)
                assert not terminated and not truncated
                if terrain.getNumSoilParticles() > 0:
                    break
            assert terrain.getNumSoilParticles() > 0
