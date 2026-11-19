# Pytest runtime cleanup: coverage rationale

## Goal

Remove only the redundant test executions approved for this MR: irrelevant
controller-backend variants, an oversized mocked target-latching matrix, and a
duplicate CLI rejection check. Preserve tests for distinct device behavior,
numerical methods, physical motion, reset isolation, and invalid inputs.

The starting suite has 1,556 collected cases: 1,555 passing and one existing
Controller-only skip. The verified result is 1,518 cases: 38 fewer executions,
with that skip retained. A collected parameter combination counts as a case;
this change does not delete 38 test functions.

## Implementation Steps

1. Override `mock_controller` parameters explicitly on backend-independent
   tests. Leave its default `(True, False)` matrix on joystick tests.
2. Express the cylindrical mapping combinations as keyboard once, Controller,
   and raw Joystick, retaining every command and scale combination.
3. Keep position and pose cases in the relative-target lifecycle test, using
   one mocked solver and ten successive action applications.
4. Remove the standalone `--realtime -1` rejection test whose exact input and
   assertion remain in the parameterized invalid-values test.
5. Audit collection and unchanged assertions, verify the focused tests and
   numerical methods, check that the retained latching tests reject a simulated
   regression, and run the full default five-worker suite.

## Decisions

- Changes are confined to tests and this rationale. The existing five-worker
  scheduling and dummy-audio improvements remain part of the MR.
- Do not change production/framework code, native assets, dependencies, fixture
  scopes, physical thresholds, simulation-step counts, or memory-test cycles.
- Do not apply the other review suggestions: construction-only tests,
  configuration-storage tests, and the Forwarder memory diagnostic remain.
- Prefer explicit pytest parameters over a collection hook that silently
  filters cases. Reviewers can see each restricted backend beside its test.
- Running fewer cases is justified by the paths and assertions below, not by
  test count alone. Reduced repetition also means fewer incidental opportunities
  to expose nondeterminism; these cases were not designed as stress tests.

## 1. Controller-backend matrix: 156 to 129 cases

File: [tests/test_teleoperation.py](../tests/test_teleoperation.py).

`mock_controller` is an autouse, function-scoped fixture parameterized over
Controller (`True`) and raw Joystick (`False`). Its backend parameter selects
`controller.is_controller()`. Keyboard-only tests never consume that selection.
The mocks and their cleanup still run for those tests; only the second execution
with an irrelevant selection is removed. The dummy-audio environment setting
and keyboard callback mocking remain unchanged.

The following table enumerates every changed test in this module. Tests absent
from the table retain their existing parameters and assertions.

| Test | Cases before → after | Why the removed backend adds no distinct check |
| --- | ---: | --- |
| `test_pygame_is_imported_only_when_joystick_is_constructed` | 2 → 1 | Starts a fresh subprocess, which does not inherit the parent's Python controller monkeypatches. The same lazy-import assertions still run. |
| `test_cannot_create_control_base_class` | 2 → 1 | Checks abstract-class construction; no joystick backend is constructed. |
| `test_cannot_create_keyboard_control_with_missing_mappings` | 2 → 1 | Constructs only keyboard control. |
| `test_can_create_keyboard_control_with_correct_mappings` | 2 → 1 | Constructs only keyboard control. The test itself is retained. |
| `test_keyboard_mappings_ordered_by_action` | 2 → 1 | Checks keyboard mapping order and filtering with a real environment. |
| `test_multiple_task_space_mappings_map_to_different_actions` | 2 → 1 | Uses `MultiArmKeyboardTeleoperationCfg`, not joystick control. |
| `test_mix_of_mapping_types_ordered_by_action` | 4 → 2 | Both keyboard mapping orders remain; neither uses joystick input. |
| `test_cannot_map_reserved_keys` | 6 → 3 | All three reserved keys and both mapping kinds remain; keyboard-only contexts do not read the backend. |
| `test_cannot_map_key_twice` | 2 → 1 | Exercises keyboard key reservations. |
| `test_toggle_modifier_is_latching` | 2 → 1 | Drives keyboard callbacks through press/release transitions. |
| `test_hold_modifier_is_not_latching` | 2 → 1 | Drives keyboard callbacks through press/release transitions. |
| `test_scale_is_product_of_multiple_modifiers` | 2 → 1 | Combines keyboard modifier mappings. |
| `test_keyboard_scaling_is_applied_before_mappings_are_read` | 2 → 1 | Checks ordering of keyboard modifier and action updates. |
| `test_cylindrical_mapping_rejects_cartesian_action` | 2 → 1 | Uses `KeyboardMappingContext`; action compatibility does not depend on a joystick backend. |
| `test_fallback_input_map_rejects_reused_analog_axis` | 2 → 1 | Validates a configuration without constructing a joystick. |
| `test_fallback_input_map_is_used_for_mapping_reservations` | 2 → 1 | Already forces `controller.is_controller()` to `False` inside the test. Retain the matching `False` fixture variant. |
| `test_fallback_input_map_is_used_for_reads` | 2 → 1 | Already forces the raw Joystick backend. Custom axes, trigger normalization, and button reads remain asserted. |
| `test_fallback_reserved_events_and_help_use_resolved_indices` | 2 → 1 | Already forces the raw Joystick backend. Reserved event indices and help text remain asserted. |
| `test_cylindrical_mapping_handles_position_and_velocity` | 24 → 18 | Keyboard runs once; both actual joystick backend selections remain. Details below. |
| **Total removed** | **27 cases** | **Every test body and assertion in this module is retained.** |

The mixed cylindrical mapping test retains the following device/backend rows,
each crossed with all three commands (absolute position, relative position,
velocity) and both scales (scalar and per-axis tuple):

| Input device | `mock_controller` | Cases |
| --- | --- | ---: |
| Keyboard | `True`, unused by this branch | 6 |
| Joystick with Controller backend | `True` | 6 |
| Joystick with raw Joystick backend | `False` | 6 |

The previous second six-case keyboard row is redundant. The remaining assertions
still cover neutral values, scaling, action targets, changing measured state,
help text, and reset for all three meaningful input paths.

Backend-specific coverage remains in tests such as
`test_trigger_mapping_normalizes_and_pairs_backend_inputs`,
`test_controller_dpad_is_read_as_hat_axis`, the joystick mapping/output tests,
and the retained raw-Joystick fallback tests. The existing skipped raw-Joystick
variant of the Controller-only D-pad test is deliberately left alone.

**Review risk:** a future keyboard test could begin constructing a joystick.
At that point its explicit single-backend override must be reconsidered. The
fixture comment points here to make that dependency visible.

## 2. Relative target latching: 12 to 2 cases

File: [tests/test_task_space_actions.py](../tests/test_task_space_actions.py),
`test_relative_action_latches_pose_once_per_command`.

The previous matrix crossed two action classes, two IK method configurations,
and repetition counts of 1, 4, and 10. It constructed a fresh native Panda scene
for every combination.

- **Keep both action classes.** Position commands and full-pose commands resolve
  different targets, so these remain separate cases.
- **Use one method configuration.** This test replaces
  `compute_joint_targets()` with a recording stub. It checks the target supplied
  to the solver, not numerical differences between solvers. Method construction
  and numerical behavior remain tested separately.
- **Keep ten applications.** The old `decimation` parameter only controlled
  `range(decimation)` in this test. It did not configure environment decimation
  or run physics steps. Assertions run after every application, so the ten-call
  case still checks the first call and repeated calls, including the prefixes
  previously exercised by the one-call and four-call cases.

All original assertions remain. In particular they check that:

1. The target holds its position and orientation as measured state changes.
2. Mutating the original FK quaternion does not change the captured target.
3. Accepted actions stay accepted through repeated application.
4. The next command resolves against the latest measured pose.
5. A zero relative command targets the latest measured pose.

The test uses the same real native scene fixture and closes it as before.

### Where the other solver and runtime checks remain

- [tests/test_ik_methods.py](../tests/test_ik_methods.py):
  `test_ik_method_config_constructs_method_with_chain`,
  `test_position_ik_method_forwards_pose_target`,
  `test_position_differential_ik_translation_and_rotation`, and
  `test_velocity_differential_ik_translation_and_rotation` cover method creation,
  actual dispatch, solver variants, and numerical outcomes.
- In `test_task_space_actions.py`,
  `test_task_space_action_constructs_configured_method_class` still checks that
  action construction honors the configured method class.
- `test_task_space_action_initializes_and_resets_target_to_current_pose`,
  `test_absolute_action_uses_fixed_command_with_fresh_joint_state`, and
  `test_velocity_target_lifecycle` retain their distinct lifecycle checks.
- Physical-motion tests such as
  `test_task_space_pose_action_reaches_relative_target_in_sim`,
  `test_task_space_twist_action_follows_twist_in_sim`, and all three cases in
  [tests/test_forwarder_task_space.py](../tests/test_forwarder_task_space.py)
  are unchanged.

**Review risk:** the latching test no longer repeats its recording-stub assertions
under `PositionIKMethodCfg`. A future method-dependent change in action target
handling would require revisiting this choice. Current target handling does not
branch on that method configuration; numerical and construction tests remain.
New commands are now issued after ten applications rather than separately after
one and four as well. There is no application-count-dependent branch in the
current target-handling code; any future such behavior would need its own test.

## 3. Duplicate CLI rejection: remove one case

File: [tests/test_cli_realtime_arg.py](../tests/test_cli_realtime_arg.py).

Delete `test_realtime_arg_rejects_other_values`. Its complete behavior was:
call `parse_realtime_args(["--realtime", "-1"])` and expect `SystemExit`.

That same helper, exact argument list, and exception expectation remain in
`test_realtime_factor_arg_rejects_invalid_values` for its `value="-1"` case.
The other invalid values (`nan`, `inf`, and `invalid`) and all valid-value
tests remain. This is a duplicated case, not removal of negative-value coverage.

## Verification

Completed on 11 November 2026:

| Collection audit | Before | After | Removed |
| --- | ---: | ---: | ---: |
| `test_teleoperation.py` | 156 | 129 | 27 |
| `test_task_space_actions.py` | 83 | 73 | 10 |
| `test_cli_realtime_arg.py` | 18 | 17 | 1 |
| Affected files | 257 | 219 | 38 |
| Full suite | 1,556 | 1,518 | 38 |

- A before/after parameter audit compared the exact expected combinations,
  including all three cylindrical device/backend rows and all four invalid CLI
  inputs. Some displayed IDs change because parameter dimensions are removed;
  the audit compares their meanings rather than assuming raw ID strings match.
- A source AST comparison confirmed every retained test body in the three files
  is unchanged, except replacing the latching test's `method` variable with
  `DifferentialIKMethodCfg()` and its loop bound with ten. All assertions remain.
- The full-suite inventory comparison confirmed that every testcase ID outside
  the approved changed functions is retained, with no unrelated removals or new
  cases.
- Focused tests plus `test_ik_methods.py`: **268 passed, one skipped**, 22.02 s.
- **Negative control:** an external runtime wrapper deliberately reprocessed the
  relative command after the first `apply_actions()` call, emulating a target
  being resolved again against moving state. Both retained position/pose cases
  failed on the next target-position assertion: approximately `0.52` instead of
  `0.50`. These were the two expected assertion failures, with no setup errors.
  This demonstrates detection of that representative regression; it is not a
  proof against every possible bug. The wrapper was used only in its isolated
  process and was absent from all positive runs.
- Full default five-worker suite: **1,517 passed, one skipped, one warning**,
  **96.53 s**. The skip remains the existing Controller-only assertion; the
  warning remains the deprecated Rock-Capturing-Easy-v0 registration.
- Ruff check passed; Ruff format left all 457 Python files unchanged;
  `git diff --check` passed. Production/framework files match `HEAD`.

The previous full run, with the same scheduling flag and dummy-audio fixture but
before these removals, took 101.50 s on this server. The observed reduction is
about five seconds. These are individual runs on a Linux Threadripper server;
normal timing variation and other developer hardware can produce different
gains. The deleted cases' aggregate durations are not suite wall-time savings.

Performance runs used the existing worktree venv and AGX 2.42.3.1 deformer-fix
installation, five workers, and `NUMBA_NUM_THREADS`, `OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` set to one. Those thread controls
are benchmark settings, not new repository defaults.

The normal checks can be repeated with the configured AGX environment:

```bash
uv run pytest --collect-only -q -n 0 tests/test_teleoperation.py tests/test_task_space_actions.py tests/test_cli_realtime_arg.py
uv run pytest tests/test_teleoperation.py tests/test_task_space_actions.py tests/test_cli_realtime_arg.py tests/test_ik_methods.py
uv run pytest
uv run ruff check
uv run ruff format
```

Raw logs, JUnit XML, source snapshots, collection metadata, the isolated negative
control, and the assertion/inventory audit are kept outside the repository under
`~/projects/notes/experiments/pytest_runtime_20261111_cleanup/`.
