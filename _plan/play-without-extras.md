# Play without extras

## Goal

Implement [_spec/play-without-extras.md](../_spec/play-without-extras.md):
`play sb3`, `zero-agent` and `random-agent` work with a plain install, and
training/LeRobot commands give an install hint when their extra is missing.

Status: A, B, C, D implemented and verified.

## Implementation Steps

1. `pyproject.toml`: add `stable-baselines3>=2.7.0` to core; split
   `learn` into `sb3`, `lerobot`, `saferl`, and keep
   `learn = ["agxcave[sb3,lerobot,saferl]"]`. Relock. Core grows from 64 to 68
   packages (`stable-baselines3`, `pandas`, `pytz`, `tzdata`); no version changes.
2. `agxcave/agxrl/sb3/__init__.py`: lazy exports via module `__getattr__`,
   with `TYPE_CHECKING` imports for Pyright.
3. `agxcave/cli/optional_dependencies.py`: `require_extra(extra, feature, *modules)`
   checks with `importlib.util.find_spec` (no backend import), rejects namespace-only
   packages such as a local `wandb/` log directory, and exits with an install hint.
4. Call it before the lazy backend imports in `play_lerobot_cli.run`,
   `play_async_cli.run_client`/`run_server`, and `train_cli.run`
   (`tqdm`, `rich` for the SB3 progress bar, plus the chosen `--logger`).
5. Tests in `tests/test_play_without_extras.py`.
6. Docs: optional-extras table in `docs/getting_started.md`; `lerobot` extra in
   `docs/lerobot_ecosystem.md`; `saferl` extra in `docs/safe_rl.md`.
   Developer/CI instructions keep `--extra learn`.
7. Release note: `changes/feature-play-without-extras.md`.
8. Move `pdbpp` from core `dependencies` to the `dev` group and relock. A
   plain install no longer replaces the stdlib `pdb`; repo development
   (`uv sync` includes `dev`) still gets it.
9. Give each extra the loggers its framework imports: `wandb` in `lerobot`
   (LeRobot imports it lazily for `wandb.enable=true`); `tensorboard` and
   `wandb` in `saferl` (`safe_rl` logs via `torch.utils.tensorboard` or W&B).
   Relocked; no version changes.

## Verification

- `uv run ruff check` and `uv run ruff format`: clean.
- The no-site-packages reproduction (`python3 -S`) now reports the `sb3` install
  hint even when a local `wandb/` directory exists; installed W&B is accepted.
- With AGX 2.42.3.1 sourced: `tests/test_play_without_extras.py` and
  `tests/test_cli_startup.py` pass (27 tests). The wrapper-isolation test fails
  against the old eager `__init__`, so it guards the regression.
- Fresh venv from `uv sync --frozen --no-dev` (no extras):
  - `agxcave play sb3 agxcave/Lift-Cube-Franka-v0 pretrained/.../final_model.zip --headless --render-interval 0 --num-episodes 1`
    completes (mean reward 13.1, 249 steps).
  - `agxcave zero-agent agxcave/Lift-Cube-Franka-v0 --headless --num-episodes 1` completes.
  - `play lerobot` and `train` exit with the install hint.
- Fresh venv with only `--extra saferl`: `agxcave.agxrl.saferl`,
  `safe_rl.runners`, `safe_rl.utils.logger`, `safe_rl.utils.wandb_utils` and
  `torch.utils.tensorboard.SummaryWriter` import. A short training run could not
  be used as a check (see Known limitations).

## Decisions

- Lazy `agxrl.sb3` exports instead of moving the wrappers to `agxenvs`
  (smaller change; see spec).
- `learn` stays as an aggregate, so CI, `AGENTS.md` setup, the release steps
  and downstream `agxcave[learn]` dependencies keep working unchanged.
- No separate no-extras CI job; the fresh-process import test hides
  extra-only packages instead.

## Known limitations

- `scripts/reinforcement_learning/saferl/train.py` (unchanged by this branch)
  fails with the full `learn` venv as well: it parses arguments at module level and forces the `spawn` start
  method, so each environment worker re-runs the parser and exits on the missing
  `--task`. Out of scope here; end-to-end SafeRL training is therefore unverified.
- `scripts/reinforcement_learning/saferl/train_original.py` imports `rsl_rl`,
  which no extra (before or after this change) installs.
- `--logger neptune` (SafeRL) needs `neptune`, which no extra installs.
