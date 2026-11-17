# CSV Joint Mapping

## Goal

Implement reusable CSV lookup mappings for joint position and velocity commands
through `LookupTableJointMappingCfg` and `LookupTableJointMapping`. Verify the
feature with synthetic CSV data and the existing `JointInterface` contract.

Status: complete and verified. The config, runtime class, public exports,
synthetic tests, and release note are implemented. The final design and
verification results are recorded below.

## Scope and Existing Contract

`JointInterface` already constructs each mapping through
`mapping_cfg.class_type(mapping_cfg)`. It passes the requested joint position to
`position()` and the current joint position plus requested velocity to
`velocity()`. Both use joint interface coordinates after per-joint affine
conversion. The mapping returns actuator targets in that actuator's interface
coordinates.

This change covers loading, interpolation, validation, public exports, and target
routing tests. Preserve polynomial numerical behavior, robot configs, asset
data, packaging rules, and simulation models.

## Implementation Steps

### 1. Lookup config

`agxcave/agxenvs/assets/joint_mapping_cfg.py` defines
`LookupTableJointMappingCfg` as a subclass of `JointMappingCfg`:

| Field | Default | Meaning |
| --- | --- | --- |
| `class_type` | `LookupTableJointMapping` | Runtime implementation |
| `actuator_joint` | inherited, required | Destination actuator name |
| `csv_path: Path` | `MISSING` | CSV to load |
| `input_column: str` | `"joint_position"` | Commanded joint position samples |
| `output_column: str` | `"actuator_position"` | Actuator position samples |
| `derivative_column: str` | `"derivative"` | Actuator position derivative with respect to input position |
| `output_scale: float` | `1.0` | Tabulated output to actuator coordinate scale |
| `output_offset: float` | `0.0` | Position offset in actuator coordinates |
| `out_of_range: Literal["error", "clamp"]` | `"error"` | Behavior outside sampled input range |

Use generic column defaults and configurable names. Require the derivative
column; numerical differentiation, delimiter detection, and additional file
formats are outside this implementation. Units must be consistent with the
commanded joint and actuator; derivative units are output units per input unit.

`validate()` calls `super().validate()` and checks nonempty and distinct column
names, finite nonzero output scale, finite offset, and supported bounds policy.
The shared `JointMapping` constructor validates the completed config before
subclasses consume it, following `decision-log.md`. File I/O belongs to the
module's private `_read_csv(filepath)` function; the lookup constructor calls
stage helpers to validate table contents. The mapping helpers use
`self.cfg` rather than accepting redundant configuration arguments. The base
class retains this config and exposes `actuator_joint` through a property.
Do not load CSVs in `__post_init__`.

### 2. Runtime mapping

`LookupTableJointMapping` in `agxcave/agxenvs/assets/joint_mapping.py` implements
the following behavior:

- Load once during construction with the standard-library `csv` module and
  NumPy arrays. Retain the sample arrays and validated config reference; perform
  no file reads per command.
- Read the complete CSV as raw fields and close it before validating its data.
  The constructor stores `column_names`, calls `_read_csv`, validates structure
  with `_validate_file_structure`, parses the selected columns with
  `_parse_relevant_columns`, then calls `_validate_input_order` before retaining
  the arrays. These stages are explicit in the constructor.
- `_parse_relevant_columns` selects the three raw string columns, converts them
  together with `astype(float)`, and rejects nonfinite table values using
  `np.all(np.isfinite(parsed))`. Report failures immediately with the CSV path
  and a concise explanation; chain the original conversion exception with
  `from exc`. Do not retry values or locate individual invalid samples.
- Return input-position, output-position, and derivative NumPy arrays directly
  from `_parse_relevant_columns`. The constructor unpacks these, validates the
  input ordering, and assigns them to the runtime arrays.
- Require the selected headers, at least two rows, finite numeric values in the
  selected columns, and strictly increasing input positions. Reject duplicate
  or descending inputs rather than silently sorting. Outputs may increase or
  decrease, and input spacing need not be uniform.
- Include the CSV path and relevant column in malformed-data errors where
  applicable. Do not track source line numbers.
  Preserve useful file errors for missing or unreadable files.
- Use `numpy.interp` independently for output positions and supplied derivatives;
  no additional dependency is needed. Implement the scalar interface with
  floating-point return values compatible with the `float` annotation, including
  NumPy `float64` scalars. Explicit built-in `float` conversion is not required:

  ```text
  position(x) = output_scale * interpolate(x, output) + output_offset
  velocity(x, v) = output_scale * interpolate(x, derivative) * v
  ```

- Under `out_of_range="error"`, reject queries outside the sampled interval
  before interpolation, including the current position passed to `velocity()`.
  Include query and bounds in the error.
- Under `out_of_range="clamp"`, clamp the lookup coordinate for both methods to
  the nearest endpoint using `np.clip`. Exact endpoints return their tabulated
  values. Velocity uses the endpoint derivative, allowing movement back into
  range; it does not become zero merely because the current position is outside
  the table.
- Treat the derivative as a separately interpolated sampled quantity,
  not the exact derivative of the piecewise linear/clamped position
  approximation. Do not impose equality between its samples and finite
  differences of output samples.
- Keep physical travel limits in the existing joint/controller layer. Do not
  introduce robot-specific geometry, calibration discovery, or scene changes.

The new config and implementation are exported from
`agxcave/agxenvs/assets/__init__.py`. `JointInterface` dispatches through the
existing contract without production changes.

### 3. Tests and release note

`tests/test_joint_mapping.py` uses synthetic CSVs created with `tmp_path`.
It covers exact samples, endpoints, nonuniform spacing, interpolation, configurable
column names, both derivative signs, positive/negative/zero velocity commands,
output scaling and offset, bounds policies, malformed data/configs, and missing
files. Use `math.nan` and `math.inf` in invalid-config fixtures. Use expected
values derived independently from small test tables.

`tests/test_joint_interface.py` covers lookup-based position and velocity routing,
use of the current joint position for velocity conversion, and existing
duplicate-actuator rejection. These parametrized tests also cover polynomial
position and velocity behavior. Generic config copying and dictionary conversion
coverage belongs to the shared config tests.

Config docstrings describe the CSV columns, units, output conversion, and bounds
policy. `changes/feature-joint-mapping-lookup-table.md` records the feature using
the repository's release-note indentation rules.

## Verification

Validation commands:

```bash
uv run ruff check
uv run ruff format --check
uv run pytest -k 'joint_mapping or joint_interface'
```

Source the local AGX Dynamics environment if `AGX_DIR` is unset; existing package
imports and joint-interface tests use AGX. Test data and numerical expectations
must remain independent of robot geometry and external files.

Acceptance: both mapping implementations work through the existing interface;
lookup positions, velocities, validation, and bounds behavior match the documented
contract on synthetic data. Verification requires no robot-specific CSVs, model
changes, or agreement with measured/model geometry.

Latest verification:

- `uv run ruff check` passed.
- `uv run ruff format --check` passed: all 461 files already formatted.
- `uv run pytest -k 'joint_mapping or joint_interface' --tb=short` passed:
  92 tests in the final suite.
- `uv run pyright` reported the same three pre-existing errors as before this
  change, in SB3 environment/wrapper code and the excavator curriculum. No new
  type errors remain; `pyright-status.txt` already records this baseline.
- Coverage verifies conversion errors retain the CSV path and original
  exception, invalid table values are rejected, and invalid input ordering is
  rejected after a valid prefix.
- Scoped `git diff --check` passed. The plan contains no external local paths.

The loader also rejects ambiguous duplicate selected headers, malformed CSV
quoting, and rows whose field count differs from the header. Synthetic tests
cover these checks.

## Decisions

- Keep the feature independent of robot-specific data, geometry, and calibration.
- Keep the configuration contract and runtime behavior in the mapping classes.
- Use configurable column names with generic defaults and linear interpolation
  of the supplied position and derivative data.
- Reject out-of-range queries by default; clamping is explicit. Do not implicitly
  carry over polynomial extrapolation.
- Validate finalized config on implementation construction; do not modify
  `decision-log.md`.
- Retain the existing mapping dictionary as the configuration source of truth.
  Do not introduce a redundant selector or switch live simulations.
- Preserve existing robot mapping selections and defaults.
- Inverse mappings, effort conversion, data generation, and broad controller
  refactoring are outside this change.
- Keep tracked documentation free of external local paths.
