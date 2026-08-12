# Goal

Simplify terrain heightfield configuration around `TerrainBaseCfg.heightfield`, with a flat plane as the default and explicit configurations for generated and NPZ-backed heightfields.

# Implementation Steps

1. [Completed] Configure the default heightfield as a `HeightfieldGeneratorCfg` using `FlatCfg`.
2. [Completed] Rename the artificial-terrain integration configuration to `HeightfieldGeneratorCfg` and the NPZ configuration to `NpzHeightfieldCfg`.
3. [Completed] Change `TerrainBaseCfg.heightfield_source` to `heightfield`, defaulting to `HeightfieldGeneratorCfg(recipe=FlatCfg())`.
4. [Completed] Update terrain construction to instantiate the configured `heightfield` source.
5. [Completed] Migrate tasks, scripts, tests, and documentation from the old API.

# Verification

- Run Ruff on the changed terrain and heightfield modules.
- Add and run focused source tests when downstream usages are migrated.
- Run the broader terrain tests after receiving approval for pytest.

# Decisions

- Keep `HeightfieldSource` as the internal abstraction because sources may generate or load heightfields.
- Use `HeightfieldGeneratorCfg` specifically for the `artificial_terrains` integration.
- Implement the default plane through the existing `FlatCfg` artificial-terrain recipe, without a redundant source configuration class.
- Expose the artificial recipe as `HeightfieldGeneratorCfg.recipe: HeightfieldRecipeCfg`; raw module lists are internal to recipe configurations.
- Name combined recipes `CombinedHeightfieldRecipeCfg` to distinguish them from complete terrain-model configurations.
- Keep recipe configurations in `heightfield_recipes_cfg.py`.
- Pair `HeightfieldGeneratorCfg` with the runtime `HeightfieldGenerator` implementation.
- Propagate curriculum difficulty through the generic recipe parameter API; recipes that do not support difficulty ignore it.
- Preserve arbitrary combined-recipe updates through explicit `set_parameter()` calls that report missing and conflicting matches.
- Deliberately defer migration of breaking API usages until the next step requested by the user.
