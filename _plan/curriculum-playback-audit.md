# Curriculum playback audit

## Goal

Provide a shared task-owned playback configuration contract, integrate policy
playback callers, and add task profiles as their owners choose evaluation values.

Status: shared infrastructure committed as `26d52f93`; H1 profile and full-config
clarification committed as `9471d178`; both independent review findings fixed
in `614c08b0`. Final comment/documentation review completed on 2026-11-13. Working on
`feature/task-owned-play-mode`, based on fetched main
`10d9e449`, in the existing curriculum worktree. The two planning documents were
carried across without data loss. After confirming that they were its only unique
changes, the prior audit branch was deleted locally and remotely at user request.
The November 13 scope below supersedes the earlier proposed task migration.
External task-provider packages are outside this audit.

## Test review (2026-11-18)

Remove the registry-wide base-no-op test following Anna's review, accepted by
Nikia in this review follow-up. It repeats the same no-op assertion for each
registered task and skips task-owned profiles. Retain the caller/precedence,
training-isolation and H1-specific behavior tests. Earlier test counts and skip
reports below describe historical runs before this removal.

Verification: combined playback, CLI, async and gait test modules pass all 149
cases with no skips. Scoped Ruff/format and whitespace checks pass. Both imports
used by the removed test remain required by the retained tests and fixtures.

## Naming review (2026-11-18)

Rename the LeRobot opt-in boolean and helper keyword to `apply_play_mode`,
including synchronous/asynchronous callers, forwarding, tests and documentation.
This describes whether to apply the profile; the task configuration method
remains `play_mode()`. Defaults and playback behavior remain unchanged.

Verification: existing playback/CLI/async tests pass (157 passed, one expected
H1 base-profile skip). Scoped Ruff check/format, Pyright (zero diagnostics) and
whitespace checks pass. Sandbox attempts encountered temporary-directory/cache
permissions and import-resolution limitations; rerunning the checks outside the
sandbox with the sourced AGX environment succeeded. No tests added or removed.

## Merge with origin/main eaad6c10

Resolved the two callback conflicts by retaining `_create_eval_cfg()` in both
evaluation paths. The helper deep-copies the training configuration, applies
`play_mode()` and enables rendering. Retained main's observation-group/policy
forwarding and dictionary/VecNormalize handling, including
`get_vec_normalize_env()`, `norm_obs_keys` and reward-only normalization.
Use main's `copy.deepcopy` import style without a duplicate import.

Updated the branch's video-test doubles to implement the combined callback
interface, and main's new callback fixtures to use real ManagerBasedEnvCfg
instances with the inherited no-op hook. No tests removed or runtime adapters
added. Focused callback/playback/CLI/H1 batch: 171 passed, one expected skip in
24.85 s. Scoped Ruff/format, Pyright (zero diagnostics), and whitespace checks
passed. Merge completion remains with the user.

## Review follow-up on 9471d178 (2026-11-13)

### Findings and decisions

- SafeRL filtered explicit overrides by the literal `env.` prefix, silently
  dropping Hydra add/force-add forms before reapplying playback precedence.
  Strip already-consumed `+` operators before namespace filtering. Apply the same
  normalization in SB3's shared playback-override helper for consistent behavior.
  The actual-Hydra add-container regression also exposed compact dictionary
  syntax being misread by OmegaConf.from_dotlist. A small shared helper now uses
  Hydra's OverridesParser and builds a DictConfig; callers retain their existing
  merge/resolution order. An existing SB3 helper test also covers a relative
  agent interpolation resolved after merging with the agent's baseline fields.
- The documented standalone SB3 play script was missed in the caller audit. It
  discarded its Hydra-configured environment and parsed fresh training settings.
  Retain this supported entry point and reuse the CLI's saved-environment loader
  and override helper. Order: Hydra config -> saved env.yaml -> play_mode ->
  explicit overrides -> visible rendering -> construction. Preserve its run and
  checkpoint selection, agent config and normalization detection.
- Enforce visible rendering after saved headless configs, including a nonzero
  render interval. Do not change training/resume or policy artifact formats.
- Update the script documentation and scope table. No entry point is retired.

### Implementation and verification

- Upgraded the SafeRL boundary test to execute actual Hydra composition, covering
  ordinary, add-container and force-add seed/parameter overrides. Intercept the
  wrapper constructor before policy loading or simulation. Reuse this test rather
  than retaining its previous mocked HydraConfig.get implementation.
- Added two actual-Hydra standalone SB3 cases using the real registered H1 config,
  with and without a saved snapshot, a force-add period override, terrain override,
  frozen curriculum and saved headless/zero-render configuration.
- On the unchanged production code: ordinary SafeRL overrides passed; both
  prefixed cases and both standalone SB3 cases failed at the expected assertions.
  The first regression attempt also exposed an invalid normal override into an
  empty structured test dictionary; corrected the test fixture before the final
  1-pass/4-fail reproduction. No production workaround was added for this fixture.
- Final batch: 158 passed, one expected H1 base-no-op skip in 23.88 s across
  `test_play_mode.py`, `test_play_cli.py`, `test_hydra_utils.py` and
  `test_locomotion_gait_curriculum.py`. This adds four executions: two SafeRL
  prefix variants and two standalone SB3 snapshot/fallback cases. No tests were
  removed; the existing SafeRL test now uses real Hydra rather than a stub.
- Scoped Ruff check/format pass for all six changed Python files;
  `git diff --check` passes. Sourced project-wide Pyright analyzed 444 files and
  reported the same three existing diagnostics, matched by path/rule/message.
  No full task simulation, training, inference or visible playback was run.
- Subsequent manual validation: Nikia reported completing the suggested visible
  H1 smoke runs through both the main CLI and standalone SB3 script. No terminal
  output from those runs was provided; this is user-reported validation.
- Final cleanup removes a stale editing note and commented-out wrapper assignment,
  clarifies that saved settings are the baseline for a full-config playback
  profile, and corrects the getting-started training-video description. Runtime
  behavior is unchanged by this cleanup.

## H1 follow-up and current task inventory (2026-11-13)

General configuration clarification, 2026-11-13: Nikia confirmed the hook must
support every configured task field, including different train/play terrain
sizes. Audited all callers: they already invoke the full configuration object's
method before environment construction and pass that modified object onward.
No field allowlist, curriculum-only filtering, or runtime API redesign is needed.
Updated the base docstring and playback guide to state the full contract and show
a terrain-size example. Extended the existing shared tests with a real nested
RigidTerrainCfg to cover terrain resizing, saved settings, explicit overrides,
training isolation, video copies and the LeRobot/SafeRL construction boundaries.
No additional test functions or parameterized cases, no new H1 terrain defaults,
and no automatic shared noise/scene-size defaults are introduced by this
clarification. Focused playback/H1 tests: 54 passed, one expected skip in 20.64 s.
Scoped Ruff check/format, Pyright (zero diagnostics on the two changed Python
files), and `git diff --check` passed. Construction boundaries were intercepted;
no full task simulation or terrain allocation was performed.

After committing the framework change, Nikia requested H1 settings and an
investigation of the other tasks. Nikia explicitly selected 0.54872 seconds for
H1 playback, with the full forward range [-1, 2] m/s and advancement disabled.
The loaded lateral/yaw ranges and command timing survive. Random phase on reset
and the phase-provider term remain active. See [h1-play-mode.md](h1-play-mode.md)
for the implementation and checks. Other task behavior is unchanged.

### Inventory method and limits

Loaded all 27 registered task configs on committed framework baseline `26d52f93`
without constructing environments. Inspected active curriculum/event terms,
commands, inheritance, and the implementations that consume those values.
20 configs have active curricula; 7 do not. Absence of event terms does not imply
absence of randomness: commands, terrain recipes, and asset reset code can sample
independently. No built-in task config currently enables observation corruption
or configures observation-term noise. Policy exploration noise in agent settings
is a different mechanism.

The table groups all 27 registrations. Numeric values describe current training
configurations, not proposed defaults or recovered checkpoint state.

| Family (registrations) | Curriculum / fresh playback before an owner profile | Other sampling / randomization | Owner decision |
| --- | --- | --- | --- |
| H1 (1) | Period starts at 0.64 s and decays to 0.54872; forward range expands from [-0.5, 0.5] to [-1, 2] m/s | Velocity resampling and random reset phase; no configured randomization events | Implemented approved fixed period/range, advancement disabled |
| Excavator Reach (3) | Reach and Reach-3d schedule smoothness weight -0.01 -> -0.1 after 100k local steps, energy -0.001 -> -0.01 after 150k; Reach-Easy removes curricula | Joint reset sampling and position-command sampling; Easy narrows goals | Choose playback scoring weights and whether to retain joint/goal sampling; preserve Easy's disabled terms |
| Rock Capturing (4) | Base, Vision, and Easy-v1 have attachment/rock position curricula plus reward schedules; Easy-v0 removes curricula | Attachment joints and rock reset pose; initial rock Y [4, 4], nominal target [2.5, 6.5] m | Choose explicit reset distributions and scoring, after addressing the separate range-propagation defect below |
| Trenching with difficulty (5) | Base, Easy, Test, Vision, Vision-Easy start at configured difficulty 0.0; a 10-outcome history can change it by 0.1 within [0, 1] | Terrain generation plus, depending on variant, soil properties, tool friction and attachment pose | Earlier preference: freeze configured difficulty. Still requires progression control and a decision about each randomizer |
| Trenching-Basic-Flat (1) | No active curriculum | No event randomizers; configured flat terrain | No curriculum fix needed; owner can add a profile for another concrete need |
| Lift Cube (4) | Franka and three GoFa variants schedule action-rate/joint-velocity penalties -0.0001 -> -0.1 after 625k local steps | Cube reset X [0.4, 0.6], Y [-0.25, 0.25], Z fixed 0.055 m; goal-command sampling | Choose scoring weights; keep or select cube/goal distributions |
| WARA (5) | Two Challenge and three Lift-Part-Easy variants retain the same two -0.0001 -> -0.1 penalty schedules at 625k | Challenge randomizes part-G position and absolute mass 0.8-1.2 kg; Easy randomizes part-F pose, including yaw, without the mass event | Choose scoring and retain/disable mass and pose randomization separately; Easy does not mean curriculum-free |
| Forwarder (4) | Two Navigation and two Grasping registrations have no active curriculum | Grasping log piles use local RNG on reset, X/Y displacement up to 0.1 m, zero configured yaw deviation; navigation terrain is configured flat deformable or a deterministic rigid heightfield | No curriculum fix needed; owner can choose repeatable/fixed log arrangements through asset config |

### Variant details and risks

- Reach registrations: `Excavator-Reach-v0`, `Excavator-Reach-3d-v0`, and
  `Excavator-Reach-Easy-v0`. Reward-only schedules affect reported scoring;
  these weights are not policy observations. Starting playback's local step
  counter at zero therefore has different consequences from H1's phase mismatch.
- Rock registrations: `Rock-Capturing-v0`, `Rock-Capturing-Vision-v0`,
  `Rock-Capturing-Easy-v0`, `Rock-Capturing-Easy-v1`. Smooth-movement reward weight
  is 0.2 -> 2.0 and energy is -0.5 -> -0.1 after 150k local steps. Attachment
  progression runs from 40k to 200k, rock position from 150k to 300k. Both position
  terms mutate `env.cfg.events`, while EventManager consumes a deep copy. The
  nominal final distributions cannot be assumed to have reached training resets.
  This remains a source-traced separate defect, not a runtime-verified fix here.
- Trenching registrations: `Trenching-v0`, `Trenching-Easy-v0`,
  `Trenching-Test-v0`, `Trenching-Vision-v0`, `Trenching-Vision-Easy-v0`.
  Difficulty feeds terrain generation and termination thresholds: retain its
  provider when freezing progression. Current subclass updates terrain inputs
  before scene reset. Base/Easy/Vision randomize cohesion 0-100 Pa, friction angle
  10-50 degrees, tool friction 0.1-1.0 and attachment distance 2-4.5 m. Test disables
  the soil/tool friction events; Vision-Easy disables all three and uses a flat
  terrain recipe. Do not re-enable them in an inherited profile. The recipe's
  initial 0.2 parameter is superseded by the curriculum's configured 0.0 on reset.
- Cube registrations: `Lift-Cube-Franka-v0`, `Lift-Cube-GoFa-v0`,
  `Lift-Cube-GoFa-Task-Space-Position-v0`, `Lift-Cube-GoFa-Task-Space-Pose-v0`.
- WARA registrations: `Wara-Challenge-Joint-Space-v0`,
  `Wara-Challenge-Task-Space-v0`, `Wara-Lift-Part-Easy-Joint-Space-v0`,
  `Wara-Lift-Part-Easy-Task-Space-v0`, `Wara-Lift-Part-Easy-Policy-v0`.
  Challenge resets part G within table-centred +/-0.12 m X and +/-0.06 m Y;
  Easy resets part F within X [0.5, 1.0], Y [-0.25, 0.25], Z 0.15 m and yaw +/-pi.
  The mass event sets kilograms directly, not a multiplier on nominal mass.
- Forwarder registrations: `Forwarder-Navigation-v0`,
  `Forwarder-Navigation-RigidTerrain-v0`, `Forwarder-Grasping-v0`,
  `Forwarder-Grasping-Boom-Tip-Control-v0`. LogPileCfg.seed defaults to None;
  a fixed seed gives a repeatable sequence, not identical placement every reset.
  Explicit poses or zero displacement select different evaluation conditions.

### Owner rollout

Each owner can add `play_mode()` on their own config independently. They should
choose progression, scoring, command/reset distributions and domain randomization
separately, preserve inherited disabled terms, and test actual consumed values.
Keep unrelated saved settings intact; caller precedence already permits explicit
overrides. New tasks inherit the no-op until they deliberately define a profile.
There is no requirement to supply every value at the command line or implement
backend-specific profiles. See [playback_settings.md](../docs/playback_settings.md).

## Initial framework implementation scope (2026-11-13, commit 26d52f93)

### Decisions

- The user requested shared functionality first. Do not modify H1, Trenching,
  Rock Capturing, Reach, lifting, WARA, or other task profiles in this change.
  Previously discussed numerical choices remain follow-up work for task owners.
- Add `ManagerBasedEnvCfg.play_mode() -> None` as an in-place no-op by default.
  The profile is an explicit caller action, not an environment constructor or
  general config-parser side effect. Tasks without an override retain current
  settings and curriculum progression; this foundation is not automatic freezing.
- SB3 order: registered/Hydra-selected config -> saved YAML when present -> task
  hook -> explicit Hydra overrides -> operational playback CLI settings -> env
  construction/validation. Keep deserialization into the task-config subclass.
- LeRobot's shared environment helper gains a keyword-only playback opt-in,
  default false. Sync policy playback opts in; async policy playback opts in via
  `AgxCaveRobotConfig` and its owning adapter. Policy-controlled collection,
  teleoperation and dataset replay do not opt in merely because they use a policy
  or the same adapter.
- SafeRL's separate script explicitly invokes the hook, then reapplies explicit
  environment Hydra overrides before CLI overrides. Do not change its existing
  checkpoint format or introduce SB3-specific saved-YAML behavior.
- SB3 video evaluation copies the supplied resolved run config, applies its hook,
  and enables rendering before construction. Copy without rerunning task
  initialization, so post-construction run overrides survive. Training settings
  and workers remain untouched; evaluation does not restore their live state.
- No checkpoint state files, model archive metadata, generic curriculum-stage
  selection, opt-out CLI flag, or curriculum/manager runtime changes in this MR.

### Implementation steps

1. Implemented the base hook and the explicit caller integrations above.
2. Covered actual SB3 saved-config/hook/override order, subclass retention,
   no-snapshot fallback, and per-instance isolation. Use synthetic task profiles
   in tests, not guessed built-in task defaults.
3. Covered LeRobot workflow boundaries and rendering/episode overrides, sync/async
   caller opt-in, SafeRL hook/override order, and both video creation paths.
4. Checked all 27 registered built-in configurations remain unchanged by the no-op
   hook. Documented that future task owners must deliberately implement their own
   progression/randomization choices and preserve runtime providers.
5. Added `docs/playback_settings.md`, the getting-started link, and
   `changes/feature-task-owned-play-mode.md`. Completed the focused checks and
   same-environment Pyright comparison below. Prepared the local MR description;
   commits, pushes, publication and colleague messages remain with the user.

### Verification

- Verified this worktree's Python 3.12.10 and `agxcave.__file__`, using installed
  AGX Dynamics 2.42.3.0 bindings sourced only in check processes. No editable
  installation, package synchronization or SDK changes were made.
- 159 focused tests passed in 33.39 seconds:
  `tests/test_play_mode.py`, `tests/test_play_cli.py`,
  `tests/test_play_lerobot_async.py`, `tests/test_agxcave_robot.py`,
  `tests/test_lerobot_environment.py`, and `tests/test_hydra_utils.py`.
  Tests use actual config loading/Hydra and mocked construction boundaries or
  lightweight Gym environments, with no AGX simulation, training or video run.
- Used `uv run --no-sync pytest -o addopts=-ra -p no:cacheprovider ... -q --tb=short`
  to run serially: the existing environment lacks pytest-xdist, although the
  current main pytest configuration defaults to parallel workers. A first attempt
  with `-n 0` therefore could not start. No dependencies were changed to fix that.
- The first complete run passed 152 cases; four new saved-config cases hit the
  pre-existing None-to-integer seed update restriction. The synthetic config now
  declares a concrete integer seed, avoiding unrelated loader changes. Added a
  real Hydra subclass/method-retention case before the final passing run.
- Scoped Ruff checks and formatting passed for all 11 changed/new Python files;
  `git diff --check` passed. Project-wide Pyright on the main baseline analyzed
  443 files and found 3 errors; implementation analyzed 444 and found exactly the
  same 3 errors, matched by path/rule/message. The final test file also passes a
  scoped check with zero diagnostics. Existing errors are in SB3 `envs.py`, SB3
  `wrappers.py`, and excavator curricula; no ignores or unrelated fixes were added.
- `agxcave/agxtasks`, curriculum/manager runtime code, training entry points and
  `decision-log.md` have no modifications. All task-specific profiles are deferred.
- The new branch has no upstream rather than tracking `origin/main`. At the user's
  request, deleted `fix/restore-curriculum-state` locally and remotely after
  confirming its only unique changes were the two retained planning documents.
  Verified the remote tip and used a deletion lease to protect concurrent updates.
  The worktree directory remains in use by the new branch. The original
  uncommitted plan drafts were stashed and restored byte-for-byte before updates;
  stash `58824efd703b08ffe5722d6a877057948ffadaf0` remains as a recovery copy.
- New coverage consists of 7 test functions / 44 parameterized cases, plus 2
  additional cases on an existing async test: 46 added executions among the
  159-case focused batch. The compatibility check only asserts unchanged settings
  for tasks inheriting the base no-op; future task-owned overrides are covered by
  their own tests rather than being required to remain unchanged. Full PPO/SAC
  configuration-order cross-products are conservative coverage, not independent
  implementations of the profile mechanism.
- After adjusting that compatibility boundary, reran the new module: all 44 cases
  passed in 18.00 seconds. This also corrected the earlier hand-count: the runtime
  registry contains 27 built-in task configurations, not the audit's historical
  count of 26. The focused batch includes 113 pre-existing cases and 46 additions.

## Current proposed MR description

Title: Add task-owned playback settings across learning backends

Policy playback previously had no shared task-config hook for selecting playback
settings across the full environment configuration, including terrain size,
assets, observations, simulation, curricula, commands and randomization.
Add `ManagerBasedEnvCfg.play_mode()` and invoke it before construction in SB3
PPO/SAC, standalone SB3, sync/async LeRobot, SafeRL playback, and SB3 evaluation
videos. The base hook is a no-op; task owners can add their
profiles independently.

Add H1's chosen evaluation profile: a fixed 0.54872-second gait period and forward
commands from -1 to 2 m/s, with curriculum advancement disabled. Expose the starting
period through the existing curriculum parameters, preserving the 0.64-second
training default and gait-phase/command sampling. Other task settings remain
unchanged; their curricula and randomization are inventoried for owner follow-up.

SB3 preserves saved YAML as the baseline and applies explicit playback overrides
after the task profile. LeRobot opts in only for policy playback, preserving
collection and dataset replay defaults. Video evaluation applies the profile to
an independent copy of the resolved run config, preserving unrelated run settings.

Validation: 158 focused tests passed with one expected skip; H1 has separate
profile assertions. Coverage includes full-config changes, saved-config loading,
Hydra add/force-add parsing, override precedence and training isolation. Scoped
Ruff/format and whitespace checks pass. Project-wide Pyright reports the same
three existing diagnostics. Nikia reported completing visible H1 smoke runs
through the main CLI and standalone SB3 script. No new training was performed.
Profiles select evaluation conditions; checkpoint-state restoration is outside
this MR.

## Historical revalidation and proposal: 2026-11-12

### Baseline and repository instructions

- Read the complete November handoff, both existing plans, worktree instructions,
  decision log, setup documentation and architecture/developer guidance, plus
  current-main instruction/decision changes. Fetched origin successfully; main
  remains `4c766314`. No branch switch, merge, rebase, commit or push performed.
- The issue branch contains only these two planning documents relative to main.
  Bring the implementation baseline up to current main before production edits;
  preserve the published issue branch and its plans. Baseline update method is
  still to be settled with the user.
- Preserve the saved `env.yaml` and explicit Hydra override decisions. Do not
  modify `decision-log.md`. Current main requires a branch-named release fragment
  under `changes/` and validation after configuration is complete.
- Existing worktree Python is 3.12.10 and imports this worktree's `agxcave`.
  AGX is not sourced (`AGX_DIR` absent and `agxSDK` not discoverable). Both installed
  2.42.3 SDKs exist. No environment installation/reconfiguration was performed.

### What changed since October

- There are 27 built-in registrations (count corrected against the November 13
  runtime inventory), including the separate Forwarder task-space variant and
  the Rock-Capturing-Easy v0/v1 inheritance distinction.
- The curriculum-manager contract fix has merged. `get_term()` returns the actual
  instantiated term; metrics use named float dictionaries; reset calls stateful
  terms, including H1's phase randomization. Do not reimplement this work.
- Reset computes curricula before scene reset and command resampling. Trenching
  now uses `TrenchingDifficultyCurriculum` to synchronize terrain generation
  inputs before terrain reset. The October terrain-order caveat is superseded.
- H1 still initializes at 0.64 s, with a 0.54872 s floor and command endpoints
  -1/2 m/s. Its command `curriculum` flag gates progression, while regular command
  sampling remains active independently. Its phase provider must remain present.
- Reward-weight curricula still start from fresh environment step counters.
  SB3 saves startup YAML, not runtime curriculum progress.
- Rock position curricula still replace ranges in `env.cfg.events`, while
  `EventManager` owns a deep copy. This remains a source-traced training-time
  propagation defect, without a new runtime regression in this audit.
- SB3 playback is now `agxcave/cli/play/play_sb3_impl.py`; enum/path restoration
  updates the registered config instance in place. Task subclass methods therefore
  survive saved-YAML loading; generic-object reconstruction is not needed.
- LeRobot's helper moved to `agxcave/agxrl/lerobot/environment.py`. Both synchronous
  checkpoint playback and the async `AgxCaveRobot` adapter use it. Dataset recording
  also uses it, including policy-controlled recording; `control == "policy"` alone
  must not activate a playback profile.
- SB3 video evaluation still recreates registered defaults in both environment
  creation paths rather than using the supplied `self.env_cfg`.
- SafeRL has its own playback script under
  `scripts/reinforcement_learning/saferl/play.py`; it creates fresh Hydra-configured
  environments and has no task play hook or SB3-style saved-env loading.

### Proposed shared contract and precedence

Add a documented no-op `ManagerBasedEnvCfg.play_mode() -> None`. A task overrides
it to mutate its own config instance before construction. It may choose curriculum
initialization, progression and randomization settings. The generic caller must
not select a curriculum stage or remove required runtime providers. Do not invoke
the hook from training, the general config parser, or normal environment creation.

For SB3, propose this order:

```text
registered task config with selected Hydra configuration
-> saved env.yaml when present
-> task play_mode()
-> explicit playback Hydra overrides
-> playback CLI settings / rendering requirements
-> environment construction and validation
```

Only profile-owned settings supersede the saved baseline. Explicit playback
overrides can supply known checkpoint-specific values. A fixed profile cannot
recover arbitrary checkpoint state. Skipping the hook would expose the startup
configuration, not restore curriculum progress; the old proposed opt-out flag
has not been accepted and should not be added without a concrete need.

For LeRobot, use an explicit playback opt-in to its environment helper, default
off for dataset workflows, and apply the profile before operational CLI overrides.
It does not currently restore an environment snapshot like SB3; do not imply it
does. For SB3 videos, copy the supplied resolved run config before applying the
profile and video settings. Preserve all unrelated run settings and keep the
training config unchanged. This is fixed-profile evaluation, not a measurement
under each training worker's current curriculum state.

### Task settings and discussion status

- **Confirmed by user, 2026-11-12:** Trenching freezes its configured initial
  difficulty (normally 0.0). Keep its difficulty provider and terrain synchronization;
  disable progression explicitly rather than relying on an increment of zero.
- **Unresolved:** mature H1 period/ranges and final scheduled reward weights.
  The user correctly raised that arbitrary playback models may not have completed
  their curricula. Do not implement these values as approved defaults. The prior
  H1 proposal is evidence for one packaged policy, not a general checkpoint rule.
- **Latest preference, still under discussion:** the user is leaning toward
  task-owned playback profiles, with full intended command ranges even for an
  immature model. Treat this as evaluation against a fixed task target, not as
  evidence that training reached that range. This does not reverse the confirmed
  Trenching difficulty choice or settle H1's gait period/reward-only weights.
- **Proposed:** Rock Capturing retains its configured reset distributions while
  preventing playback drift. Resolve its evaluation scoring separately from the
  propagation defect; do not expand to nominal final ranges in this MR by default.
- Reward-only curricula can use explicit task-selected weights and disable only
  corresponding schedules. Choosing their target weights is still a task choice.
- No-curriculum/easier variants retain their settings. Parent hooks must neither
  recreate removed terms nor restore disabled randomization events. Keep H1 phase
  resets and velocity-command sampling. Do not globally remove observation noise,
  reset randomness, command sampling, or all curricula.

### Isaac Lab source check prompted by the user

Current develop's base `play_mode()` caps vectorized environment count and disables
observation corruption. Its velocity-task override changes terrain sampling/grid
settings and disables selected force/push events. These hooks receive config, not
checkpoint curriculum state; they do not establish that training completed a
curriculum. They also do not impose a generic freeze of all curriculum terms.

Older v2.3.0 uses separate `_PLAY` configs. H1's play config selects a 1 m/s forward
command and terrain/randomization settings. Franka cube lifting's play override
changes scene size and observation corruption but leaves the inherited reward
schedules configured. Thus Isaac Lab is a precedent for task-owned play settings,
not proof that every task restores or freezes its curriculum correctly.

Primary sources checked on 2026-11-12:

- https://github.com/isaac-sim/IsaacLab/blob/develop/source/isaaclab/isaaclab/envs/manager_based_rl_env_cfg.py
- https://github.com/isaac-sim/IsaacLab/blob/develop/source/isaaclab_tasks/isaaclab_tasks/core/velocity/velocity_env_cfg.py
- https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/h1/rough_env_cfg.py
- https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/lift/config/franka/joint_pos_env_cfg.py
- https://github.com/isaac-sim/IsaacLab/blob/v2.3.0/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/lift/lift_env_cfg.py

### Other-framework investigation: 2026-11-12

The user requested investigation and discussion before implementation. These are
specific inspected mechanisms, not a claim that all frameworks/tasks follow one
rule or that any framework universally restores arbitrary environment state.

| Framework/source | Inspected behavior | Relevance to AGXCave |
| --- | --- | --- |
| Legged Gym `master`, `legged_gym/scripts/play.py` | Loads registered task config, disables terrain curriculum, observation noise, friction randomization and pushes, creates environment, then loads policy. | Explicit playback conditions are separate from policy loading. These settings live in the play script rather than a task hook; use the principle, not this placement. The script does not force command ranges to curriculum maxima or explicitly disable command curriculum. |
| Ray RLlib custom evaluation example | Supplies separate evaluation `env_config`; the example evaluates corridors twice the configured training length. Curricula are implemented separately through callbacks in its curriculum example. | A fixed evaluation task may intentionally differ from current training difficulty, including for an early checkpoint. No generic maximum-stage selection follows from this API. |
| Unity ML-Agents `develop` | `GlobalTrainingStatus` stores lesson numbers in JSON outside model checkpoints. `learn.py` loads `training_status.json` on resume and writes it when the run exits; `EnvironmentParameterManager` restores lesson selection. | A concrete precedent for separate curriculum-state storage. It is run-level resume status, not a curriculum snapshot paired with each historical checkpoint. Its inference/export workflows should not be equated with immutable checkpoint-specific playback. |
| Stable-Baselines3 official callbacks | `EvalCallback` accepts a separate evaluation env. `CheckpointCallback` optionally saves VecNormalize statistics and replay buffers separately. | Our existing backend already permits deliberate evaluation environments and accompanying files. Automatic AGXCave curriculum export/restore would still need our own contract. |

Primary sources inspected:

- https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/scripts/play.py
- https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot.py
- https://github.com/ray-project/ray/blob/master/rllib/examples/evaluation/custom_evaluation.py
- https://github.com/ray-project/ray/blob/master/rllib/examples/curriculum/curriculum_learning.py
- https://docs.ray.io/en/master/rllib/api/algorithm-config.html
- https://github.com/Unity-Technologies/ml-agents/blob/develop/ml-agents/mlagents/trainers/training_status.py
- https://github.com/Unity-Technologies/ml-agents/blob/develop/ml-agents/mlagents/trainers/environment_parameter_manager.py
- https://github.com/Unity-Technologies/ml-agents/blob/develop/ml-agents/mlagents/trainers/learn.py
- https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html

#### Assessment: a separate checkpoint-associated file

A file such as `model_checkpoint_1120000_steps.curriculum.json` beside its model
ZIP is feasible without changing the ZIP. AGXCave could own one versioned format
and export/apply API for every backend. Backend integrations would only trigger
the shared export at the matching checkpoint boundary and resolve the associated
file at load time; the curriculum schema need not be duplicated per library.

Remaining work is substantive: define the state each curriculum exports, decide
how multiple training workers' different states map to one playback environment,
apply restored values to live providers/managers at the correct lifecycle point,
and guarantee matching checkpoint association across periodic/final saves. A
single overwritten run-level JSON is insufficient for old intermediate models.
Capturing curriculum settings also does not reproduce the entire physics/RNG
trajectory. Full training resume would need more state than frozen evaluation.
Existing policies cannot recover historical state that was never saved.

#### Assessment: task-owned profiles and maximum ranges

The inspected examples support separating intended evaluation conditions from
the conditions reached during training. A fixed full command range therefore
does not require assuming the policy mastered it: early checkpoints can simply
perform worse on the same target task. This is a defensible comparison policy,
not an external-framework requirement. Distinguish command-range choices from
H1's gait period, which changes a phase signal supplied to the policy, and from
reward-weight choices, which change scoring.

Recommendation for discussion: task-owned profiles first, covering all audited
task families and included callers; provisionally use full intended H1 command
ranges, retain the confirmed configured-difficulty freeze for Trenching, and
choose gait/reset/scoring settings explicitly per task. Do not implement a generic
"maximize every curriculum" rule. Keep a checkpoint-associated state file as a
separate optional extension if a concrete need for automatic historical-condition
restoration warrants the added state contract and save/load integration.

### Proposed MR scope and verification

1. Establish the current-main implementation baseline, settle remaining task
   defaults, and update this plan before implementing them.
2. Add the shared contract and integrate SB3 PPO/SAC, synchronous/async LeRobot
   policy playback, and SB3 training-video evaluation. Decide explicitly whether
   SafeRL joins this MR; document any deferred caller without claiming all backend
   coverage. Keep dataset creation, teleoperation and training environments intact.
3. Add task profiles across the audited families with explicit progression control
   where providers must survive; keep the Rock training defect separate.
4. Test the real saved-config/Hydra/caller order, including no-snapshot fallback,
   subclass retention and explicit overrides. Test inherited/disabled terms and
   repeated config instances for training/play leakage.
5. Exercise real managers and environment reset lifecycle for H1 phase/command
   sampling, enough successful/failed Trenching episodes to trigger progression,
   reward scoring from the first reset, and unchanged training progression.
6. Cover LeRobot playback opt-in versus policy-controlled dataset creation, and
   video config copies preserving unrelated resolved run settings.
7. Establish the intended sourced AGX runtime before native checks; request the
   focused native test batch under the user's established workflow. Run scoped
   Ruff/format checks and compare Pyright diagnostics with the actual baseline.
   Add the current-policy release fragment and a reviewable MR description; do
   not commit, push, publish an MR, or message colleagues without instruction.

## Historical October audit

## Findings

The 26 built-in task registrations use the same environment/config machinery.
SB3 playback restores startup `env.yaml` when present and creates fresh managers.
The training CLI writes that snapshot before creating the training environments;
checkpoint/final saves do not update it with runtime curriculum state.
`ManagerBasedEnv.total_step_count` starts at zero. Loading PPO does not transfer
the model's timestep counter or training workers' curriculum state into the new
environment. Curriculum computation remains active on episode reset in play.

| Task family | Configured curriculum | Current fresh-play behavior | Consequence |
| --- | --- | --- | --- |
| Unitree H1 | Walking period and command-range progression | Starts at 0.64 s and initial command range; can progress again | Phase observations and command distribution differ from mature training |
| Trenching, Easy, Test, Vision, Vision-Easy | Success-based difficulty | Starts at configured 0.0 and adapts based on playback outcomes | Different success/failure thresholds and terrain difficulty settings; evaluation difficulty drifts |
| Rock Capturing, Easy-v1, Vision | Joint/rock reset-position progression, plus reward-weight schedules | Starts with initial ranges and a zero schedule counter | Intended reset-distribution mismatch; see separate propagation defect below |
| Excavator Reach and Reach-3d | Smoothness and energy reward-weight schedules | Starts with initial weights until local step thresholds are reached | Different reported rewards; weights are not inputs to PPO.predict |
| Lift-Cube Franka and all GoFa variants | Action-rate and joint-velocity reward-weight schedules | Starts at -0.0001 instead of scheduled -0.1 | Different reported rewards, not a gait-like policy-input mismatch |
| WARA challenge and lift-part variants | Same two reward-weight schedules | Same startup-weight behavior | Scoring mismatch, not a gait-like policy-input mismatch |
| Forwarder navigation/grasping, Trenching-Basic-Flat, Rock-Capturing-Easy-v0, Excavator-Reach-Easy | No active curriculum in these configs | Fixed configured task | No curriculum-progress mismatch to recover |

The two Rock-Capturing-Easy versions differ: v0 explicitly removes curricula;
v1 inherits them. Trenching-Easy retains its parent's difficulty curriculum.
`RockReachDifficultyCurriculum` and the standalone schedule utility functions
are defined but not wired into any built-in task config.

### Trenching detail

`DifficultyCurriculum` stores a rolling success history and changes
`env.difficulty`. The task starts at 0.0, uses a ten-outcome history, and changes
difficulty by 0.1. Terminations interpolate bucket-height, fill-ratio and speed
thresholds from this value. A reset event also updates the terrain recipe's
difficulty parameter. Terrain generation occurs before reset events, so that
event should not be described as regenerating the current terrain immediately.
Variants with flat recipes can ignore the recipe parameter while still using
the adaptive termination thresholds.

### Rock Capturing propagation defect

Both position curricula write their new ranges into `env.cfg.events`.
`ManagerBase.__init__` deep-copies a manager's config, and `EventManager.reset`
executes its copied term parameters. Replacing ranges on the original config
therefore does not change the ranges consumed by the event manager. This is a
training-time defect as well as a playback concern, identified by source trace;
a focused runtime regression is still needed before changing production code.

The configured rock Y range is initially [4, 4] and targets [2.5, 6.5]. The joint
curriculum targets joint-interface limits. Do not assume existing policies
were actually trained over those final distributions simply because the
curriculum logged increasing progress.

## Implementation Steps

1. Broaden the proposed config `play_mode()` contract beyond the H1 caller.
   Keep task-specific evaluation choices in task configs. Preserve saved-env
   restoration and explicit-override precedence.
2. Give H1 a fixed evaluation gait/command profile, retaining its phase provider.
3. Give Trenching an explicit configurable evaluation difficulty and freeze its
   progression. Preserve the difficulty provider needed by rewards, terminations
   and terrain events. Choosing the evaluation value is a task-design decision;
   selecting the maximum is not recovery of a checkpoint's trained value.
4. For reward-only curricula, select declared evaluation weights and disable
   further scheduling in each owning task family. Keep no-curriculum variants'
   settings intact. Verify the resulting score through the actual reward manager.
5. Resolve the Rock Capturing propagation defect with its own focused regression
   and review scope before changing its playback distribution. Use explicit
   reset ranges for evaluation; avoid silently claiming old policies learned
   the nominal final ranges.
6. Apply the hook consistently to SB3 and LeRobot policy playback. LeRobot
   currently creates fresh registered config through `dataset_utils.create_env`
   and retains curricula even when it removes task-specific terminations.
   Keep dataset recording and teleoperation from acquiring playback changes
   accidentally through that shared helper.
7. Review SB3 training-video evaluation too: `_evaluate_and_record` currently
   parses fresh registered config, ignoring the supplied `self.env_cfg` and
   training workers' state. Use an explicit evaluation profile and preserve run
   config overrides. Document fixed evaluation versus training-state monitoring.

## Verification

- Test playback config loading/override order and opt-out behavior across callers.
- Test actual H1 phase output and frozen Trenching difficulty after enough
  successes/failures to have triggered progression in training.
- Test actual reset-event parameters in Rock Capturing, not only values on
  `env.cfg` or reported curriculum progress.
- Test final reward calculations for a representative reward-only task.
- Cover inheritance and the Easy-v0/Easy-v1 distinction; no-curriculum tasks
  must retain their configured behavior.
- Ensure playback config changes do not leak into new training instances.
- Ask before pytest or visible simulator runs, as required by AGENTS.md.

## Decisions

- This is a framework-wide evaluation-configuration gap, with task-dependent
  consequences. A blanket `curriculums = None` cannot address it safely.
- A playback profile selects intended evaluation settings; it does not recover
  exact state for arbitrary intermediate checkpoints. Logs and manual overrides
  can supply known values without changing existing ZIP artifacts.
- Keep implementation pending review of the expanded scope. The previous
  H1-only plan is insufficient as the complete framework plan.

## Source map

- Persistence: `agxcave/cli/train_cli.py` and
  `agxcave/cli/play/play_sb3_cli.py`.
- Lifecycle: `agxcave/agxenvs/manager_based_env.py` and
  `agxcave/agxenvs/managers/{manager_base,event_manager,reward_manager}.py`.
- Generic curricula: `agxcave/agxenvs/mdp/curriculums.py`.
- Excavator curricula: `agxcave/agxtasks/excavator/mdp/curriculums.py`.
- Task consumers/configs: `agxcave/agxtasks/{locomotion,excavator,manipulation,WARA,forwarder}`.
- Other inference callers: `agxcave/cli/play/play_lerobot_cli.py`,
  `agxcave/agxrl/lerobot/dataset_utils.py`, and `agxcave/agxrl/sb3/callbacks.py`.
