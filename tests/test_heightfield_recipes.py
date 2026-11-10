import numpy as np
import pytest

from agxcave.agxenvs.terrains.heightfield_recipes_cfg import (
    AndFlatInCenterCfg,
    AndMountainsInHorizonCfg,
    ExplicitFunctionCfg,
    AndSetDifficulty,
    FlatCfg,
    MountansInHorizonCfg,
)


def test_combined_recipe_propagates_difficulty_to_supported_recipe():
    difficulty_recipe = AndSetDifficulty(difficulty=0.2)
    recipe = FlatCfg() + (FlatCfg() + difficulty_recipe)

    updated = recipe.set_parameter("difficulty", 0.75)

    assert updated == 1
    assert recipe.modules[-1] == ("Scale", 0.75)


def test_recipe_without_difficulty_ignores_update():
    recipe = FlatCfg()

    updated = recipe.set_parameter("difficulty", 0.75)

    assert updated == 0
    assert recipe.modules == [("Plane", {})]


def test_combined_recipe_updates_arbitrary_parameter():
    recipe = FlatCfg() + AndFlatInCenterCfg(width=5.0)

    updated = recipe.set_parameter("width", 7.0)

    assert updated == 1
    assert recipe.children[1].width == 7.0


def test_combined_recipe_reports_and_updates_parameter_name_conflicts():
    recipe = AndFlatInCenterCfg(width=5.0) + MountansInHorizonCfg(width=30.0)

    updated = recipe.set_parameter("width", 7.0)

    assert updated == 2
    assert recipe.children[0].width == 7.0
    assert recipe.children[1].width == 7.0


def test_combined_recipe_reports_missing_parameter():
    recipe = FlatCfg() + AndSetDifficulty()

    updated = recipe.set_parameter("missing", 1.0)

    assert updated == 0


@pytest.mark.parametrize("resolution", [(150, 150), (300, 300)])
@pytest.mark.parametrize("difficulty", [0.0, 0.75])
def test_low_horizon_hills_preserve_work_area_and_existing_curriculum(resolution, difficulty):
    from agxcave.agxenvs.terrains.heightfield_source import HeightfieldGenerator
    from agxcave.agxenvs.terrains.heightfield_source_cfg import HeightfieldGeneratorCfg

    base = ExplicitFunctionCfg(function="0.03*x + 0.02*y") + AndSetDifficulty(difficulty=difficulty)
    recipe = base + AndMountainsInHorizonCfg(width=28, height_scale=0.4)

    def generate(cfg):
        return HeightfieldGenerator(HeightfieldGeneratorCfg(recipe=cfg)).generate(
            resolution=resolution, size=(30.0, 30.0), rng=np.random.default_rng(7)
        )

    original = generate(base)
    result = generate(recipe)
    x = np.linspace(result.extent[0], result.extent[1], resolution[0], endpoint=False)
    y = np.linspace(result.extent[2], result.extent[3], resolution[1], endpoint=False)
    xx, yy = np.meshgrid(x, y)
    work_area = np.hypot(xx, yy) <= 10.0
    # Native Donut has Gaussian tails: less than 2 cm within the 10 m work radius.
    np.testing.assert_allclose(result.heights[work_area], original.heights[work_area], atol=0.02, rtol=0)
    delta = result.heights - original.heights
    assert delta.min() >= -1e-12
    assert 0.8 < delta.max() < 2.6
    np.testing.assert_array_equal(result.heights, generate(recipe).heights)
    assert recipe.set_parameter("difficulty", 1.0) == 1
    updated = generate(recipe)
    expected = generate(ExplicitFunctionCfg(function="0.03*x + 0.02*y"))
    np.testing.assert_allclose(updated.heights[work_area], expected.heights[work_area], atol=0.02, rtol=0)
