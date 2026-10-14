from typing import Any, cast

from agxcave.agxenvs.terrains.heightfield_recipes_cfg import (
    AndFlatInCenterCfg,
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
    recipe = FlatCfg() + cast(Any, AndFlatInCenterCfg)(width=5.0)

    updated = recipe.set_parameter("width", 7.0)

    assert updated == 1
    assert recipe.children[1].width == 7.0


def test_combined_recipe_reports_and_updates_parameter_name_conflicts():
    recipe = cast(Any, AndFlatInCenterCfg)(width=5.0) + cast(Any, MountansInHorizonCfg)(width=30.0)

    updated = recipe.set_parameter("width", 7.0)

    assert updated == 2
    assert recipe.children[0].width == 7.0
    assert recipe.children[1].width == 7.0


def test_combined_recipe_reports_missing_parameter():
    recipe = FlatCfg() + AndSetDifficulty()

    updated = recipe.set_parameter("missing", 1.0)

    assert updated == 0
