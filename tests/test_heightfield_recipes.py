from agxcave.agxenvs.terrains.heightfield_recipes_cfg import (
    AndSetDifficulty,
    FlatCfg,
)


def test_combined_recipe_propagates_difficulty_to_supported_recipe():
    difficulty_recipe = AndSetDifficulty(difficulty=0.2)
    recipe = FlatCfg() + (FlatCfg() + difficulty_recipe)

    recipe.set_difficulty(0.75)

    assert difficulty_recipe.difficulty == 0.75
    assert recipe.modules[-1] == ("Scale", 0.75)


def test_recipe_without_difficulty_ignores_update():
    recipe = FlatCfg()

    recipe.set_difficulty(0.75)

    assert recipe.modules == [("Plane", {})]
