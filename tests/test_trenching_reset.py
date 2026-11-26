from functools import wraps
from types import SimpleNamespace
from typing import Any, cast

import pytest

from agxcave.agxenvs import ManagerBasedEnv
from agxcave.agxenvs.managers import CurriculumManager
from agxcave.agxenvs.terrains.heightfield_recipes_cfg import AndSetDifficulty, CombinedHeightfieldRecipeCfg
from agxcave.agxenvs.terrains.heightfield_source import HeightfieldGenerator
from agxcave.agxenvs.terrains.terrain_model import DeformableTerrain
from agxcave.agxtasks.excavator.trenching.config.trenching_cfg import ObservationsCfg, TrenchingEnvCfg
from agxcave.agxtasks.excavator.trenching.config.trenching_easy_cfg import TrenchingEasyEnvCfg
from agxcave.agxtasks.excavator.trenching.config.trenching_test_cfg import TrenchingTestEnvCfg
from agxcave.agxtasks.excavator.trenching.config.trenching_vision_cfg import TrenchingVisionEnvCfg
from agxcave.agxtasks.excavator.trenching.config.trenching_vision_easy_cfg import TrenchingVisionEasyEnvCfg


DIFFICULTY_VARIANTS = [TrenchingEnvCfg, TrenchingEasyEnvCfg, TrenchingTestEnvCfg, TrenchingVisionEnvCfg]
ALL_VARIANTS = [*DIFFICULTY_VARIANTS, TrenchingVisionEasyEnvCfg]


def difficulty_in_recipe(recipe):
    if isinstance(recipe, AndSetDifficulty):
        return recipe.difficulty
    if isinstance(recipe, CombinedHeightfieldRecipeCfg):
        values = [difficulty_in_recipe(child) for child in recipe.children]
        return next((value for value in values if value is not None), None)
    return None


def test_trenching_curriculum_updates_terrain_recipe_before_generation(reset_env):
    cfg = TrenchingEnvCfg()
    cfg.curriculums.difficulty.params["maxlen"] = 1
    reset_env.scene.terrain = SimpleNamespace(cfg=cfg.scene.terrain)
    reset_env.curriculum_manager = CurriculumManager(cfg.curriculums, reset_env)
    recipe = reset_env.scene.terrain.cfg.heightfield.recipe
    for outcome, expected in ((None, 0.0), ("success", 0.1), ("success", 0.2), ("fail", 0.1)):
        if outcome is not None:
            reset_env.extras["termination_reason"] = outcome
        reset_env.curriculum_manager.compute()
        assert reset_env.difficulty == pytest.approx(expected)
        assert difficulty_in_recipe(recipe) == pytest.approx(expected)


def headless_cfg(cfg_type, tmp_path):
    cfg: Any = cfg_type()
    cfg.scene.terrain.heightfield.recipe.set_parameter("folder", str(tmp_path / "terrain"))
    cfg.sim.headless = True
    cfg.sim.render_interval = 0
    cfg.scene.reset_relaxation.render_relaxation = False
    cfg.scene.viewer = None
    if isinstance(cfg, TrenchingVisionEnvCfg):
        vision_cfg = cast(Any, cfg)
        vision_cfg.scene.cabin_camera = None
        vision_cfg.observations = ObservationsCfg()
    cfg.curriculums.difficulty.params["maxlen"] = 1
    return cfg


@pytest.mark.parametrize("cfg_type", DIFFICULTY_VARIANTS, ids=lambda cfg: cfg.__name__)
def test_trenching_reset_generates_terrain_with_current_episode_difficulty(cfg_type, monkeypatch, tmp_path):
    generations = []
    sequence = []
    original_generate = HeightfieldGenerator.generate

    def record_generate(source, **kwargs):
        generations.append(difficulty_in_recipe(source.cfg.recipe))
        sequence.append("generate")
        return original_generate(source, **kwargs)

    cfg = headless_cfg(cfg_type, tmp_path)
    attachment = cfg.events.randomize_attachment
    if attachment is not None:
        original_attachment = attachment.func

        @wraps(original_attachment)
        def record_attachment(env, **kwargs):
            sequence.append("attachment")
            return original_attachment(env, **kwargs)

        attachment.func = record_attachment
    monkeypatch.setattr(HeightfieldGenerator, "generate", record_generate)
    env = None
    try:
        env = ManagerBasedEnv(cfg)
        generations.clear()
        sequence.clear()
        for outcome, expected in ((None, 0.0), ("success", 0.1), ("success", 0.2)):
            if outcome is not None:
                env.extras["termination_reason"] = outcome
            start = len(generations)
            sequence.clear()
            env.reset()
            assert generations[start:] == pytest.approx([expected])
            assert env.difficulty == pytest.approx(expected)
            assert cast(DeformableTerrain, env.scene.terrain).renderer.isValid()
            assert sequence == (["generate", "attachment"] if attachment is not None else ["generate"])
    finally:
        if env is not None:
            env.close()
        else:
            from agxcave.agxenvs.sim import SimulationContext

            if SimulationContext._singleton is not None:
                SimulationContext._singleton.close()


def test_trenching_reset_creates_renderer_for_headless_session(tmp_path):
    cfg = headless_cfg(TrenchingEnvCfg, tmp_path)
    cfg.sim.render_interval = 1
    env = ManagerBasedEnv(cfg)
    try:
        assert env.app is not None, "A positive render interval must create an application"
        assert env.app.options().headless
        env.reset()
        assert cast(DeformableTerrain, env.scene.terrain).renderer.isValid()
    finally:
        env.close()
