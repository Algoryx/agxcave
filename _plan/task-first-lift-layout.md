# Task-First Lift Layout

## Goal

Introduce a task-first folder structure for manipulation lift tasks while preserving the current robot-first import paths and registered task IDs during the transition.

## Implementation Steps

1. Add a new `agxcave/agxtasks/manipulation/lift/` package.
2. Add `config/franka/` and `config/gofa/` packages under the new lift package.
3. Add a shared `manipulation/lift/lift_env_cfg.py` for the common lift task pieces.
4. Add robot-specific `joint_position_env_cfg.py` modules for Franka and GoFa.
5. Point task registrations at the new task-first config entry points.
6. Keep old robot-first modules in place as compatibility paths.

## Verification

1. Confirm the new package paths import successfully.
2. Confirm `gym.register` entry points now reference the new `joint_position_env_cfg.py` paths.
3. Confirm old robot-first import paths still resolve through compatibility shims.
4. Run Ruff on the touched files.

## Decisions

- Preserve existing task IDs and old module paths for compatibility.
- Use `joint_position_env_cfg.py` for robot-specific lift variants to leave room for future IK and velocity variants.
