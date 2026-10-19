# Code Review: fix/affine-scaling-for-velocity-actions

- Branch: `fix/affine-scaling-for-velocity-actions`
- Base: `b2f331fb310b9c07c1c8dcea1310e1fdcfbbbeb6` (`origin/main` merge base)
- Reviewed: 2026-10-19
- Scope: committed branch diff; working tree clean
- Verification: Not run: project instructions require asking before running pytest, and no tests or static checks were requested.

## Purpose of Changes

Correct velocity command conversion when a joint uses affine coordinate scaling. Position mapping includes an offset, while velocity mapping applies only the scale. The change also updates the implicit joint controller and related task-space calculations to use the coordinate-appropriate conversion.

## Architectural Changes Made

`Affine` now exposes distinct position and velocity mapping methods. Joint state, range limits, articulation targets, task-space actions, and LeRobot conversion code use the position methods where offsets apply; task-space velocity actions and the implicit velocity controller use the velocity methods. The old generic `map` and `inv_map` names are removed and documented as a breaking change in the release log. Tests cover positive and negative scales and nonzero offsets.

## Suggested Important Changes

No important changes suggested. Review was limited to source and diff inspection; tests and static checks were not run.
