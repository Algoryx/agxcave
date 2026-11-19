# Align SB3 and LeRobot training artifact paths

## Goal

Keep new SB3 and LeRobot training runs under one dedicated training-output
root, with each run's models, configuration, Hydra metadata, and training
metrics together. General tool and inference logs remain under logs/.

Status: layout approved by the user on 28 October 2026; implementation and
regression tests written. Scoped Ruff and whitespace checks pass. The user's
first pytest run found 23 failures. After reproducing and fixing the Hydra
fixture and argument-order issues, the original 174-test selection passes.
Pyright comparison completed with user authorization: main and this branch
both report 16 errors and no warnings, with no introduced or resolved diagnostics.
Starting main revision: 1441555c. The user committed the initial implementation
as f529a215. A follow-up fix for YAML output-group precedence is implemented
and verified; its results are recorded separately below. No agent commits,
pushes, merges, or training runs.

Review status, 29 October 2026: addressing Anna's comments one at a time.
Comment 1 simplifies the getting-started instructions for choosing an output
folder; it removes working-directory internals and output-group precedence
details from the beginner training-artifacts section. This is a documentation
change only; the implemented override behavior and regression tests are unchanged.

Comment 2, first part: Anna and the user agreed to include full task IDs in
both framework paths, preserving namespaces and versions. Initially implemented
sb3/<experiment>/<task>/<run> and lerobot/<policy>/<task>/<run>, where a task
such as agxcave/Task-v0 contributes namespace and task directory components.
SB3 uses the CLI task; LeRobot recipes infer a versioned task from local
meta/info.json robot_type or accept an explicit task=... override. Arbitrary
robot labels require an explicit task. Input validation prevents task IDs
from escaping the output root. Explicit output/model paths stay supported.
The first part was verified and committed by the user as bb1d4a74. The user
reverted its releaselog edit before merging main; the combined final release
entry is restored with the second part below. The user's previous
YAML-precedence fix is committed as af662c50 and documentation simplification
as 3d4962d4. No agent commits or staging were performed.

Comment 2, second part: preserve LeRobot training's independence from AGX
setup. The user confirmed this interpretation. Current base is 6e99cf64,
including main at 2616ea24. Implemented a shared, simulation-independent Hydra
defaults context and used it from both frameworks. LeRobot composes task,
run_dir, and sweep_dir defaults before the user's recipe and supplies the
run/sweep/working-directory settings automatically. Removed duplicated defaults
and Hydra output blocks from all three bundled recipes. YAML/CLI selections and
run_dir/sweep_dir/task overrides keep precedence. The original Hydra root config
is restored on exit. Documentation and the combined release entry are updated.

## Implementation Steps

Final review, 30 October 2026: reject occupied training destinations before
Hydra writes run metadata, job logs, or sweep metadata. Use scoped Hydra
run/multirun-start callbacks; job-start callbacks are too late in Hydra 1.3.
Preflight the standard sweep's resolved job destinations before launch, retaining
timestamp caches and checking for duplicate destinations. Keep framework-owned
collision policies: LeRobot permits overwrite/resume, SB3 refuses existing
training artifacts. Retain trainer-side checks. Verify rejected directories
byte-for-byte and by file modification times with custom metadata locations,
working-directory changes, explicit output settings, and sweep jobs.

Review follow-up, 30 October 2026: omit only the default agxcave/ namespace
from task folders in both frameworks. Keep versions and custom namespaces,
validate IDs before removing the prefix, and preserve full task IDs in CLI,
dataset metadata, and Hydra configs. Update the shared path helper, transfer
helper, examples, release note, and run/sweep regression expectations. Explicit
output/model paths remain unchanged; no existing artifacts are moved.
The user requested final-layout wording in the guides, helper docstring, and
release entry, without explanations of intermediate namespace layout choices.

Review follow-up, 30 October 2026: the user approved Anna's task-first SB3
layout, agxcave_outputs/sb3/<task>/<experiment>/<run>. Update the shared default
for single runs and sweeps, standalone playback timestamp lookup, transfer helper,
documentation, release note, and regression expectations. Preserve explicit
run/model paths and LeRobot's policy-first layout. Verify experiments for one
task share its parent folder, task versions/namespaces remain separate, and
explicit output settings still win.

Review follow-up, 30 October 2026: condensed the LeRobot output-path documentation
using Anna's proposed three-paragraph structure. Kept default run/sweep paths,
artifact locations, destination overrides, train-directory collision/overwrite
behavior, and the shared-task requirement for dataset sweeps. Verified wording
against the current wrapper and path defaults; documentation-only change with
whitespace validation. No implementation or test changes.

1. Agreed default root and override contract:
   agxcave_outputs/sb3/<task>/<experiment>/<run> and
   agxcave_outputs/lerobot/<policy>/<task>/<run>. Relative defaults are based on
   the command's original working directory; absolute destinations are supported.
   Task folders omit agxcave/ while retaining custom namespaces and versions.
2. Configure training-specific Hydra run/sweep defaults before Hydra starts.
   Use Hydra's resolved runtime output directory for the training run instead
   of creating another timestamped SB3 directory inside the callback. Keep
   generic Hydra behavior for playback, data tools, and other frameworks scoped
   separately. Implemented as framework-specific hydra/output config groups,
   used as scoped defaults only inside the training entry points. LeRobot also
   composes application defaults into the global package before its recipe.
   Explicit YAML defaults-list selections and CLI selections retain
   normal Hydra precedence. The original Hydra config is restored after the
   call, including composition failures; the shared hydra_task_config decorator
   is unchanged.
3. Preserve standard hydra.run.dir, hydra.sweep.dir, and hydra.sweep.subdir
   overrides, and LeRobot's existing run_dir/sweep_dir recipe settings. Avoid
   introducing a competing CLI path mechanism unless a concrete need emerges.
4. Send SB3 checkpoints, final model, env.yaml, agent.yaml, normalization state,
   video/evaluation artifacts, and TensorBoard to the selected run directory.
   Explicitly redirect TensorBoard for resumed policies. Preserve saved
   effective configuration and portable agxcave:// asset paths.
5. Update LeRobot recipe defaults while retaining run/.hydra and
   run/train/checkpoints/<checkpoint>/pretrained_model. Installed LeRobot
   0.6.1 retains the supplied output directory for local resume but can choose
   a separate destination for Hub resume without --output_dir. The wrapper
   now supplies that argument together with --config_path and restores argv
   after the call. Overwrite stays restricted to the selected train directory.
6. Update affected standalone SB3 training/play consumers and genuine path
   assumptions in documentation, templates, cluster helpers, and gitignore.
   Local SB3 W&B files now use the selected run; LeRobot already places them
   under its training output. Preserve explicit legacy model paths.
7. Add focused regression tests and a next-unreleased releaselog entry.

## Verification

- Metadata-protection review, 30 October 2026: 12 new collision regressions
  failed before the fix, confirming that existing destinations were accepted
  and metadata rewritten. The final expanded selection passed 251 tests in
  61.24 seconds, with the same previously observed AGX SWIG shutdown message
  and exit zero. Logs: local_only/metadata-preflight-before-fix.txt and
  local_only/metadata-preflight-final-pytest.txt. Coverage includes file bytes
  and modification times, default/custom/disabled metadata directories, chdir,
  single runs and sweeps, later-job collisions before any job runs, custom YAML
  output groups, user callbacks, scoped Hydra state restoration, and explicit
  overwrite/resume including shared sweep destinations.
- Scoped Ruff lint/format and whitespace checks pass. Pyright on the five
  changed Python files reports zero errors and warnings. Report:
  local_only/metadata-preflight-pyright.txt. No policy training or downloads.
- Namespace-omission review, 30 October 2026: 228 focused dataset, SB3/LeRobot
  path, Hydra-default, recipe, playback, and resume tests passed in 46.20 seconds.
  Regression cases cover omission of only agxcave/, retained versions/custom
  namespaces, registration prefixes, full inferred/configured task IDs, single
  runs/sweeps, and explicit output/model paths. Log:
  local_only/omit-agxcave-namespace-pytest-final.txt. The initial run caught three
  failures because resolve_dataset_task returned the newly shortened path;
  it now validates and returns the full task ID separately. The known AGX SWIG
  EulerAngles shutdown message remains; pytest exited zero. Unchanged SB3 utility
  tests with the previously recorded Windows separator failures were outside
  this selection; their fixes remain on main.
- Scoped Ruff lint/format and whitespace checks pass. Pyright on all six changed
  Python files reports zero errors and warnings. Report:
  local_only/omit-agxcave-namespace-pyright.txt. No training, downloads, artifact
  migration, staging, or commits were performed.
- Task-first SB3 review, 30 October 2026: focused path, normalization/resume,
  playback, Hydra, and LeRobot-default checks completed with 159 passed and two
  existing Windows separator-assertion failures in 40.67 seconds. Both failures
  are in unchanged tests/test_sb3_utils.py (final-model and checkpoint expected
  VecNormalize paths); their portable tmp_path fixes already exist on main in
  637bc778, but this worktree has not merged that revision. All task-first path,
  namespace/version separation, experiment grouping, sweep, explicit override,
  and playback/resume checks passed. Log: local_only/sb3-task-first-pytest.txt.
- Scoped Ruff lint/format and whitespace checks pass. Pyright on the three
  changed Python files reports zero errors and warnings with the worktree's
  activated environment. Its first sandboxed attempt could not resolve installed
  packages; the approved rerun outside the sandbox resolved them. Report:
  local_only/sb3-task-first-pyright.txt. Existing artifacts were not moved.
- LeRobot Hydra-defaults follow-up: initial existing training-path tests passed
  (93 tests), and all 22 new default-configuration tests passed. Coverage checks
  minimal recipes without output/Hydra fields, default single runs and sweeps,
  explicit YAML/CLI folder overrides, inherited custom output groups, working
  directory overrides, and root-config restoration after success/failure.
  Final combined regression passed: 241 tests in 55.43 seconds, using the
  worktree's Python 3.12.10 environment with AGX 2.42.3.0 sourced. The process
  emitted the previously observed AGX SWIG EulerAngles leak message at shutdown.
  Log: local_only/lerobot-hydra-full-pytest.txt. Scoped Ruff lint/format and
  whitespace checks also pass.
- Final Pyright comparison (1.1.414): current main at 2616ea24 (436 files) and
  the branch including this follow-up (440 files) both report 16 errors and
  zero warnings. Comparing normalized diagnostics finds zero introduced or
  resolved diagnostics. Reports: local_only/pyright-main.json,
  local_only/pyright-branch.json, and local_only/pyright-comparison.json.
  Approved checks have finished; results are saved. Work is stopped while the
  user is away, pending their return and final review/commit instructions.
- AGX-free verification: a clean child process removes AGX environment variables,
  AGX SDK entries from PATH, and PYTHONPATH; an import hook rejects AGX and
  simulation-module imports. The real LeRobot output helper successfully
  composes/resolves a minimal recipe without entering a training callback.
- Separate local dependency finding: the full Windows LeRobot script crashes
  during native PyArrow imports before it imports the changed AGXCave helper.
  The committed wrapper reproduces the same crash without AGX setup. Importing
  pyarrow.dataset first lets the full new wrapper display resolved configuration
  without AGX. No production dependency workaround or package changes are folded
  into this MR. Logs/reproducer are under local_only/unsourced-*.txt and
  local_only/probe_lerobot_unsourced.py / probe_lerobot_direct.py. This limits
  full-script startup validation in this local environment; the strict AGX-free
  regression targets the new configuration helper. No policy training was run.
- Task-ID review follow-up: all 219 targeted training/configuration/playback
  tests passed in 47.93 seconds. Coverage includes namespace/version separation,
  metadata inference and explicit task overrides, task input validation, default
  sweeps, explicit legacy/custom paths, and forwarding pipeline interpolations
  without resolving unused output defaults. Scoped Ruff check/format on all
  11 changed Python files and git diff --check pass.
- Task-ID Pyright comparison: exported source at the exact merged main revision
  eb21e2a2 into ignored local_only/pyright-main-eb21 because current main has
  since advanced with unrelated CurriculumManager changes. Used Pyright 1.1.414,
  the issue worktree's Python 3.12.10 environment, and sourced AGX 2.42.3.0 for
  both runs. Baseline: 435 files, 16 errors, zero warnings. Branch: 437 files,
  16 errors, zero warnings. Normalized comparison finds zero introduced or
  resolved diagnostics. The first sandboxed source export failed in Git LFS;
  the complete export and valid baseline check used approved escalation.
- Latest task-ID reports: local_only/task-output-paths-pytest-final.txt,
  local_only/pyright-task-main-eb21.json, local_only/pyright-task-branch.json,
  and local_only/pyright-task-comparison.json. Earlier reports below describe
  the preceding implementation/review rounds.
- Anna review comment 1 (29 October): inspected the documentation diff and
  passed git diff --check. No Python changes or runtime checks for this edit.
- Passed: scoped Ruff check and format checks on all 13 changed Python files;
  git diff --check. Recheck after any subsequent changes.
- Passed after the user's authorization to reproduce failures: 40 tests in
  test_training_artifact_paths.py, test_lerobot_train_config.py, and
  test_hydra_utils.py; then the original 174-test selection, covering training
  configuration, normalization resume, Hydra, SB3/LeRobot playback, and async
  CLI behavior (174 passed in 30.53 seconds). AGX 2.42.3.0 was sourced and the
  issue worktree's own Python 3.12.10 environment was used.
- Logs: local_only/artifact-paths-pytest.txt contains the reproduced failures;
  local_only/artifact-paths-pytest-fixed.txt contains the 40-test verification;
  local_only/artifact-paths-pytest-full.txt contains the 174-test verification.
- The first sandboxed reproduction could not access pytest's temporary/cache
  directories; subsequent runs used approved escalation. The successful test
  process exits zero and emits an AGX SWIG EulerAngles leak message at shutdown.
- Passed Pyright regression comparison: Pyright 1.1.414 on main at 1441555c
  (434 files) and this branch including the new tests (435 files), using the
  issue worktree's Python 3.12.10 environment and AGX 2.42.3.0 for both runs.
  Both report 16 errors, zero warnings, and zero information diagnostics.
  Comparing relative file paths, severity, rule, and message (ignoring line
  shifts) finds zero introduced and zero resolved diagnostics.
- Reports: local_only/pyright-main.json, local_only/pyright-branch.json, and
  local_only/pyright-comparison.json. Initial sandboxed interpreter probes
  could not resolve installed dependencies; valid reports came from approved
  unsandboxed runs. No package installation, GUI probe, simulation, or policy
  training has been run.
- YAML output-group review follow-up: eight new regression cases failed
  against f529a215, confirming explicit YAML selections were being replaced.
  After the fix, 23 focused artifact/Hydra tests passed. Expanded the cases
  to cover YAML/CLI precedence in both directions and scoped restoration
  after composition errors; the original selection plus these regressions
  now passes all 192 tests in 45.23 seconds. Output is saved in
  local_only/yaml-output-pytest-full.txt. Scoped Ruff check/format and
  whitespace checks pass on the final changes.
- Repeated the same-environment Pyright comparison after the YAML fix:
  main at 1441555c and this branch both report 16 errors and zero warnings;
  there are zero introduced or resolved diagnostics. The JSON reports above
  now contain these latest results. The follow-up changes remain uncommitted.
- Exercise actual Hydra configuration/startup and training plumbing, including
  defaults, explicit overrides, custom configs, single runs, and multiruns.
- Verify metadata and model outputs share the same resolved run directory,
  including with hydra.job.chdir enabled and launches from another directory.
- Verify fresh/resumed SB3 TensorBoard and checkpoint destinations, adjacent
  configs/normalization files, and playback of explicit existing checkpoints.
- Verify LeRobot run/direct-model resolution, saved Hydra config lookup,
  resume destination, and safe collision/overwrite handling in temporary paths.
- No long training job is needed to verify path selection. Do not claim a
  real LeRobot training run without suitable data and an authorized run.

## Decisions

Accepted design and implementation choices:

- Preflight uses run/multirun-start callbacks, before Hydra metadata and job
  logging. The standard basic sweep is composed for validation before launch,
  copying Hydra's timestamp cache and setting per-job indices. Framework-owned
  validators report whether reuse is permitted, preserving LeRobot overwrite
  and resume behavior. Duplicate destinations are rejected under error policy.
  Callbacks abort with SystemExit because Hydra suppresses ordinary callback
  exceptions as warnings. Hydra runtime configuration/read-only flags and the
  scoped root config are restored even after rejection. Trainer checks remain.
- Review revision: task folders omit the agxcave/ prefix in both frameworks.
  Preserve other namespaces and task versions, and strip registration import
  prefixes before validation as before. This affects only derived output paths;
  task IDs used by registration, metadata, commands, and config remain complete.
- Prefer agxcave_outputs/ over outputs/ because the latter already holds
  unrelated generated files. Separate sb3/ and lerobot/ immediately below it.
- Preserve framework-specific checkpoint formats and LeRobot's train/ child.
- Let Hydra select each run directory once, before the trainer executes.
- Use <task>/<experiment>/sweeps/<sweep-id>/<job-number> for SB3 multiruns and
  <policy>/<task>/sweeps/<sweep-id>/<job-number> for LeRobot. Dataset-ID sweeps can supply
  an explicit shared task or a common sweep_dir when no single task is known
  before Hydra launches the jobs.
- Keep TensorBoard below the SB3 run in tensorboard/.
- Resume SB3 into a new run by default, reading the source checkpoint and
  matching normalization state without overwriting the source run.
- Default timestamps include microseconds. SB3 checks for existing training
  contents and exclusively creates a .agxcave-training marker to prevent two
  trainers from sharing the destination. It preserves existing models and
  effective env.yaml/agent.yaml on rejection. Run/multirun-start preflight checks
  now reject collisions before Hydra writes metadata/logs; trainer-side checks
  remain in place as well.
- Respect explicit Hydra output-group and metadata-subdirectory overrides.
- Remove LeRobot's directory-name heuristic: a run named hydra or myhydra
  now still writes to <that-run>/train, never a sibling run's train directory.
- Resolve relative checkpoint and dataset paths against the launch directory
  so Hydra changing cwd does not redirect those inputs.
- Standalone SB3 scripts retain their existing trainer/configuration semantics
  while sharing the new output defaults and resume logger destination.
- Regression fix: task fixtures remove only their own ConfigStore entry;
  restoring the whole store discards lazily registered Hydra plugin configs.
  Hydra flags precede positional overrides; LeRobot sweep tests put -m first.
- Review follow-up: the previous CLI-injected hydra/output=agxcave_sb3 choice
  overrode explicit YAML output-group selections. Reproduced in eight cases
  (primary/included YAML, custom/default group, single run/multirun). Replace
  the CLI override with a context manager that copies Hydra's root config,
  changes only its default output choice, and restores that config in finally.
  This preserves the rest of ConfigStore, including lazily registered plugins.
  Regression coverage also checks explicit CLI precedence and restoration after
  successful calls and composition failures.
- The historical explicit checkpoint in cluster_experiments/train_continue.sh
  intentionally remains under logs/sb3; existing artifacts were not moved.

Scope constraints:

- Do not change decision-log.md or the H1 locomotion experiment worktree.
- Do not migrate/delete existing artifacts or move bundled pretrained models.
- SafeRL conventions and dataset/cache/export paths are outside this issue.
- No commits, pushes, merges, or long training without explicit instruction.
