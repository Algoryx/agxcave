# Specification: Play Without Extras

## Goal

A plain `uv sync` (no extras) supports `agxcave play sb3`, `zero-agent`, and
`random-agent`, including both shipped pretrained policies. Training and
LeRobot remain opt-in through extras, and fail with a clear install hint when
missing.

Status: A, B, C, D implemented (see `_plan/play-without-extras.md`).

## Background

- `play sb3` imports `stable_baselines3` (`PPO`, `SAC`, `VecNormalize`).
- `zero-agent`/`random-agent` import `agxcave.agxrl.sb3.wrappers`. Those
  wrappers do not use SB3, but the package `__init__` eagerly imports
  `callbacks`, `envs`, `vecenv_wrapper`, which do.
- Plain `stable-baselines3` needs `cloudpickle`, `gymnasium`, `matplotlib`,
  `numpy`, `pandas`, `torch`. All except `pandas` (+ `pytz`, `tzdata`) are
  already core. The heavy parts are in `stable-baselines3[extra]` and `lerobot`.

## Changes

**A. SB3 playback in core**
- Add `stable-baselines3>=2.7.0` (no `[extra]`) to core `dependencies`.
- Make `agxrl/sb3/__init__.py` load its exports lazily (same pattern as
  `agxrl/lerobot/__init__.py`), so importing `agxrl.sb3.wrappers` does not
  load SB3 callbacks, envs or vec-env code. Moving the wrappers to `agxenvs`
  was considered; not needed once SB3 is core, and it would churn tests that
  load `wrappers.py` by file path.

**B. Extras per framework**
- `sb3`: `stable-baselines3[extra]`, `tensorboard`, `tqdm`, `wandb`.
- `lerobot`: the existing `lerobot[...]` pins, plus `wandb` (LeRobot does not
  depend on it, but imports it when training with `wandb.enable=true`).
- `saferl`: `safe-rl-lib`, `tensorboard` (its default logger uses
  `torch.utils.tensorboard`), `wandb` (`--logger wandb`).
- `learn`: alias for `agxcave[sb3,lerobot,saferl]`, so existing installs, docs
  and CI keep working.

**C. Clear errors**
- `play lerobot`, `play-async lerobot`, and `train` exit with a message naming
  the extra to install when its backend package is missing.
- Treat namespace-only package specs as missing, since a local `wandb/` log
  directory can otherwise masquerade as the W&B package.

**D. `pdbpp` to the `dev` group (approved)**
- Not imported or referenced anywhere in the repo; added 2025-08-11 together
  with other "missing packages". It replaces the stdlib `pdb` module in any
  environment that installs `agxcave`, including downstream projects.
- Move it to the `dev` dependency group.

## Out of scope

- Loading SB3 checkpoints without SB3.
- A separate CI job installing without extras (covered by an import-isolation
  test instead).
